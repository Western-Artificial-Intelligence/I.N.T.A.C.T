"""The loop: every condition run identically, on a freshly rounded model, one row per measurement.

    python run_sweep.py            # pilot sweep (~49 conditions)
    python run_sweep.py --quick    # tiny smoke test
    python run_sweep.py --previous-token-411-only   # sensitivity check: FP32 + the two induction scopes, with
                                                    # 4.11 as the only previous-token head (results_prev411/)

Raw results go to <results_dir>/raw/<condition>/ (summary.json, prompts.csv, heads.csv). Finished conditions are
skipped on rerun, so a crash never costs more than one condition.
"""

import csv
import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from time import monotonic

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

import metrics
import patching
from config import Config, from_args
from quantize import build_model
from tasks import make_induction, make_ioi
from circuits import ALL_HEADS, IOI_CIRCUIT, KEEP_POSITION, PREVIOUS_TOKEN_SENSITIVITY_HEAD, heads_of, induction_scores
from circuits import (load_induction_circuit, save_induction_circuit, save_threshold_sensitivity,  # noqa: E402
                      select_induction_circuit, threshold_sensitivity)


def setup(cfg):
    """Seed + deterministic torch + no grad; load GPT-2 tokenizer and HF model; build IOI data, induction data and
    perplexity windows. Returns (tokenizer, base_hf, ioi_data, induction_data, ppl_windows)."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    base = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    data = make_ioi(tokenizer, cfg.n_ioi_per_template, cfg.seed)
    ind = make_induction(cfg.n_induction, cfg.induction_half_len, cfg.seed)
    return tokenizer, base, data, ind, metrics.load_ppl_windows(tokenizer, cfg)


def induction_circuit(fp_model, ind, cfg) -> dict:
    """Selected once on the FP model, then frozen to disk so every condition watches the same heads."""
    heads_file = Path(cfg.results_dir) / "induction_heads.json"
    report_file = Path(cfg.results_dir) / "induction_thresholds.json"

    # already picked on an earlier run -> reuse that exact list, never re-pick
    picked_now = not heads_file.exists()
    if picked_now:
        # first run: pick on the FP model and freeze it to disk
        circuit = select_induction_circuit(fp_model, ind.tokens, cfg)
        if cfg.previous_token_411_only:
            circuit["previous token"] = [PREVIOUS_TOKEN_SENSITIVITY_HEAD]
        save_induction_circuit(circuit, cfg.results_dir)
        print(f"induction circuit: picked on FP32 and saved to {heads_file}")
    else:
        circuit = load_induction_circuit(cfg.results_dir)
        print(f"induction circuit: loaded from {heads_file}")

    # +-0.1 cutoff report (#8), saved next to the list. Made with every new pick, and also for results folders that
    # have a list but no report yet
    if picked_now or not report_file.exists():
        report = threshold_sensitivity(fp_model, ind.tokens, cfg)
        save_threshold_sensitivity(report, cfg.results_dir)
        print(f"cutoff report saved to {report_file}")

    print(f"  induction: {circuit['induction']}  previous token: {circuit['previous token']}")
    return circuit


@torch.no_grad()
def measure_condition(model, data, ind, windows, ind_circuit, fp_head_out=None, head_map=False):
    """Everything we measure on one model. Returns (summary, prompts, heads, head_out).

    prompts = {(task, metric): [n] per-prompt values}; heads = {metric: [L, H]}. analyze.py reads these exact keys:
      1. Benchmark       ("ppl", "window_loss")
      2. IOI behaviour   ("ioi", "logit_diff" | "correct" | "top1" | "io_prob"), ("ioi", "dla:<class>") per class;
                         heads "dla", "att_io", "att_s2", "out_norm", and "cos_fp" (vs fp_head_out) when given
      3. Patching        clean -> flipped twin: ("ioi", "ld_corrupt" | "ld_circuit_patch" | "ld_rest_patch");
                         heads "patch" (144-head map) only if head_map
      4. Faithfulness    circuit alone, everything else mean-ablated over ABC twins: ("ioi", "ld_faith")
      5. Self-repair     mean-ablate the 3 name movers: ("ioi", "ld_nm_ablated"), ("ioi", "dla_nm_ablated:<class>")
      6. Induction       ("induction", "lp_second" | "lp_first" | "lp_corrupt" | "lp_circuit_patch");
                         heads "induction_score", "prev_token_score"
    summary = {"ppl", "logit_diff", "accuracy", "faithfulness" (ld_faith / logit_diff),
               "circuit_patch_recovery", "induction_lp_second"}. head_out = [L, H, N, d_model] at the end position.
    """
    losses = metrics.window_losses(model, windows)
    prompts = {("ppl", "window_loss"): losses}
    logits, clean = model.run_with_cache(data.tokens, names_filter=lambda n:
                                         n.endswith(("hook_z", "hook_pattern", "ln_final.hook_scale")))
    behaviour = metrics.ioi_behaviour(logits, data)
    del logits
    prompts.update({("ioi", k): v for k, v in behaviour.items()})
    head_out = metrics.head_outputs_at(model, clean, data.pos["end"])
    dla = metrics.direct_logit_attribution(model, clean, data, head_out)
    heads = {"dla": dla.mean(-1), "att_io": metrics.attention_to(clean, data, "IO"),
             "att_s2": metrics.attention_to(clean, data, "S2"), "out_norm": head_out.norm(dim=-1).mean(-1)}
    if fp_head_out is not None:
        heads["cos_fp"] = metrics.cosine_per_head(head_out, fp_head_out)
    for group, values in metrics.class_sums(dla, IOI_CIRCUIT).items():
        prompts["ioi", f"dla:{group}"] = values

    if head_map:
        logits, corrupt = model.run_with_cache(data.flipped, names_filter=lambda n: n.endswith("hook_resid_pre"))
    else:
        logits = model(data.flipped)
    floor = metrics.logit_diff(logits, data)
    del logits
    prompts["ioi", "ld_corrupt"] = floor
    clean_ld = behaviour["logit_diff"].mean()
    if head_map:
        heads["patch"] = patching.head_patch_map(model, data, clean, corrupt, clean_ld, floor.mean())
        del corrupt
    circuit_heads = heads_of(IOI_CIRCUIT)
    rest = sorted(set(ALL_HEADS) - set(circuit_heads))
    for key, selected in (("ld_circuit_patch", circuit_heads), ("ld_rest_patch", rest)):
        logits = patching.run_with_heads_patched(model, data.flipped, clean, selected)
        prompts["ioi", key] = metrics.logit_diff(logits, data)
        del logits
    del clean

    means = metrics.template_means(model, data, data.abc)
    length = data.tokens.shape[1]
    keep = metrics.keep_mask(data, IOI_CIRCUIT, KEEP_POSITION, length)
    logits = model.run_with_hooks(data.tokens, fwd_hooks=metrics.mean_ablation_hooks(keep, means))
    faith = metrics.logit_diff(logits, data)
    prompts["ioi", "ld_faith"] = faith
    del logits
    keep = metrics.ablate_heads_mask(data, IOI_CIRCUIT["name mover"], length)
    with model.hooks(fwd_hooks=metrics.mean_ablation_hooks(keep, means)):
        logits, ablated = model.run_with_cache(data.tokens, names_filter=lambda n:
                                               n.endswith(("hook_z", "ln_final.hook_scale")))
    prompts["ioi", "ld_nm_ablated"] = metrics.logit_diff(logits, data)
    ablated_dla = metrics.direct_logit_attribution(model, ablated, data)
    for group, values in metrics.class_sums(ablated_dla, IOI_CIRCUIT).items():
        prompts["ioi", f"dla_nm_ablated:{group}"] = values
    del logits, ablated, means

    logits, clean = model.run_with_cache(ind.tokens, names_filter=lambda n: n.endswith("hook_z"))
    copying = metrics.induction_logprob(logits, ind)
    del logits
    prompts.update({("induction", k): v for k, v in copying.items()})
    prompts["induction", "lp_corrupt"] = metrics.induction_logprob(model(ind.corrupt), ind)["lp_second"]
    logits = patching.run_with_heads_patched(model, ind.corrupt, clean, heads_of(ind_circuit))
    prompts["induction", "lp_circuit_patch"] = metrics.induction_logprob(logits, ind)["lp_second"]
    del logits, clean
    heads["induction_score"], heads["prev_token_score"] = induction_scores(model, ind.tokens, ind.half_len)
    recovery = patching.normalized_recovery(prompts["ioi", "ld_circuit_patch"].mean(), clean_ld, floor.mean())
    summary = {"ppl": losses.mean().exp().item(), "logit_diff": clean_ld.item(),
               "accuracy": behaviour["correct"].mean().item(), "faithfulness": (faith.mean() / clean_ld).item(),
               "circuit_patch_recovery": float(recovery), "induction_lp_second": copying["lp_second"].mean().item()}
    return summary, prompts, heads, head_out


def write_condition(out_dir: Path, meta: dict, summary: dict, prompts: dict, heads: dict):
    """Write prompts.csv (task, metric, idx, value), heads.csv (metric, layer, head, value), then summary.json
    (meta + summary). summary.json is written last: its existence is the "this condition is done" marker."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "prompts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "metric", "idx", "value"))
        for (task, metric), values in prompts.items():
            writer.writerows((task, metric, i, value) for i, value in enumerate(values.tolist()))
    with (out_dir / "heads.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "layer", "head", "value"))
        for metric, values in heads.items():
            for layer, row in enumerate(values.tolist()):
                writer.writerows((metric, layer, h, value) for h, value in enumerate(row))
    marker = out_dir / "summary.json"
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps({**meta, **summary}, indent=2) + "\n")
    temp.replace(marker)


def conditions(cfg):
    """Yield (name, bits, scope, control): "fp32" first; then for each bits, scope "all" x every control, and every
    other scope with "rtn". Names look like "b4_all_noise", "b4_circuit-ioi_rtn" (":" -> "-")."""
    yield "fp32", None, "all", "rtn"
    for bits in cfg.bits:
        if cfg.previous_token_411_only:
            scopes = ("circuit:induction", "rest:induction")
        else:
            for control in cfg.controls:
                yield f"b{bits}_all_{control}", bits, "all", control
            scopes = cfg.scopes
        for scope in scopes:
            yield f"b{bits}_{scope.replace(':', '-')}_rtn", bits, scope, "rtn"


def main():
    """1. setup; write <results_dir>/config.json.
    2. Build FP32, select/freeze the induction circuit, measure FP32 once to get fp_head_out.
    3. For each condition not already done: build a fresh model, measure (head_map only for scope "all" + rtn),
       write_condition, print one progress line with ppl / LD / faithfulness / patch / induction and seconds.
    """
    cfg = from_args("Measure GPT-2 circuits under weight rounding")
    root = Path(cfg.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    settings = json.loads(json.dumps(asdict(cfg)))  # JSON represents tuple settings as lists
    if config_path.exists():
        # A setting added to Config after this folder was started takes its default, so old folders still resume
        previous = json.loads(json.dumps({**asdict(Config()), **json.loads(config_path.read_text())}))
        previous["results_dir"] = cfg.results_dir  # the same directory may be reached by another path
        if previous != settings:
            raise ValueError(f"Configuration differs from {config_path}. Choose a separate --results-dir.")
    elif cfg.previous_token_411_only and (root / "induction_heads.json").exists():
        raise ValueError("Choose a separate --results-dir for the 4.11 run.")
    else:
        temp = config_path.with_suffix(".tmp")
        temp.write_text(json.dumps(settings, indent=2) + "\n")
        temp.replace(config_path)

    raw = root / "raw"
    pending = [row for row in conditions(cfg) if not (raw / row[0] / "summary.json").is_file()]
    if not pending:
        print("All settings already finished.")
        return
    tokenizer, base, data, ind, windows = setup(cfg)
    fp = build_model(base, tokenizer, None, cfg=cfg)
    circuit = induction_circuit(fp, ind, cfg)
    fp_head_out = None
    if pending[0][0] != "fp32":
        # Some settings still need a cosine reference. Rebuild just the FP activations.
        _, cache = fp.run_with_cache(data.tokens, return_type=None, names_filter=lambda n: n.endswith("hook_z"))
        fp_head_out = metrics.head_outputs_at(fp, cache, data.pos["end"])
        del fp, cache
    for name, bits, scope, control in pending:
        start = monotonic()
        if bits is None:
            model = fp
            del fp
        else:
            model = build_model(base, tokenizer, bits, scope, control, cfg)
        summary, prompts, heads, output = measure_condition(
            model, data, ind, windows, circuit, fp_head_out, head_map=scope == "all" and control == "rtn")
        if bits is None:
            fp_head_out = output
        write_condition(raw / name, {"condition": name, "bits": bits, "scope": scope, "control": control},
                        summary, prompts, heads)
        print(f"{name}  ppl={summary['ppl']:.2f}  LD={summary['logit_diff']:.3f}  "
              f"faith={summary['faithfulness']:.3f}  patch={summary['circuit_patch_recovery']:.3f}  "
              f"induction={summary['induction_lp_second']:.3f}  {monotonic() - start:.1f}s", flush=True)
        del model, output, prompts, heads


if __name__ == "__main__":
    main()
