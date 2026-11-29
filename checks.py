"""The gate (outline steps 4 and 5). Nothing gets compressed until every row says PASS.

    python checks.py [--quick]

Part A: on the uncompressed model, do our measurements reproduce the published IOI results?
Part B: does the pipeline invent drift when nothing changed?
"""

import os
import torch
import json
import sys
from pathlib import Path

from config import from_args
from run_sweep import setup, induction_circuit, measure_condition
from quantize import build_model, load_tl
from circuits import IOI_CIRCUIT
from patching import normalized_recovery
from transformer_lens import HookedTransformer

os.environ.setdefault("TQDM_DISABLE", "1")

rows = []


def check(name, passed, detail):
    """Record one row in `rows` and print "PASS"/"FAIL", the check name and its detail on one line."""
    # creates a dict to store in the rows
    res = {
        "name": name,
        "passed": bool(passed),
        "detail": detail
    }

    rows.append(res)

    # prints PASS/FAIL, the check's name and its detail on one line
    status = "PASS" if res["passed"] else "FAIL"
    print(f"{status}  {name}  {detail}")


def top(t, k, largest=True):
    """The k largest (or smallest) entries of an [L, H] tensor as [((layer, head), value), ...]."""
    flat = t.flatten()  # flattens the t

    # grabs the values and indices from the top k
    values, indices = flat.topk(k, largest=largest)  # largest gives the k largest items

    res = []
    n_heads = t.shape[1]

    # builds the list
    for value, index in zip(values.tolist(), indices.tolist()):
        layer = index // n_heads  # how many rows came before
        head = index % n_heads   # how far into row

        res.append(((layer, head), value))  # saves the pair

    return res


def max_abs_diff(a: dict, b: dict) -> float:
    """Largest absolute difference across every tensor of two same-keyed dicts."""
    # checks if keys match
    assert a.keys() == b.keys(), "the two runs measured different metrics"

    max_num = 0.0

    for key in a.keys():
        # convert both values into tensors
        a_tensor = torch.as_tensor(a[key]).float()
        b_tensor = torch.as_tensor(b[key]).float()

        # compares the difference between keys
        diff = a_tensor - b_tensor
        abs_diff = diff.abs()
        res = abs_diff.max()
        res = res.item()

        if res >= max_num:
            max_num = res

    return max_num


def mean_of(prompts: dict, key: tuple) -> float:
    """Mean over prompts of one per-prompt metric from measure_condition, e.g. ("ioi", "logit_diff")."""
    return torch.as_tensor(prompts[key]).float().mean().item()


def main():
    """Run every check, write <results_dir>/checks.json, exit 1 if any failed.

    A. Reproduce the published results on FP32
       - twin prompts line up token for token (flipped differs only at S2; one length per template)
       - IOI logit diff in [3.0, 4.2] (Wang: 3.56); IOI accuracy > 0.9
       - >= 2 of the 3 name movers in the top-3 positive DLA; 10.7 or 11.10 in the top-3 negative DLA
       - faithfulness in [0.70, 1.05] (Wang: ~0.87)
       - self-repair: backup DLA > 1.5x when name movers are ablated; LD drop < half the name movers' direct effect
       - induction: repeated half > 5 nats easier than first half; induction circuit patch recovers > 80%
    B. No invented drift
       - our HF -> TL load == plain HookedTransformer.from_pretrained("gpt2"), max |dlogit| < 1e-4
       - FP vs FP through the whole pipeline: every value within 1e-6; normalized metrics == 1; head cosines == 1
       - INT16 rounding changes every summary metric < 0.5%
    """
    # Creates config and perform setup
    cfg = from_args("Perform safety checks before trusting results")
    tok, base_hf, data, ind, windows = setup(cfg)

    # FP32 model and circuit
    fp_model = build_model(base_hf, tok, None, cfg=cfg)
    ind_circuit = induction_circuit(fp_model, ind, cfg)

    # Measure once
    summary, prompts, heads, head_out = measure_condition(fp_model, data, ind, windows, ind_circuit)

    # Part A checks
    # flipped twin differs from the clean prompt in exactly one token, at S2 (else every patching number is off)
    n = len(data)
    rows_idx = torch.arange(n)
    differs = data.tokens != data.flipped                     # [N, T] True where the twins differ
    one_diff = (differs.sum(dim=1) == 1).all().item()          # exactly one differing token per prompt
    at_s2 = differs[rows_idx, data.pos["S2"]].all().item()     # ...and it's the S2 token
    check("Twins differ only at S2",
          one_diff and at_s2,
          f"{int((differs.sum(dim=1) == 1).sum())}/{n} prompts differ in exactly 1 token, at S2: {at_s2}")

    # every prompt of a template has the same length, so template means and positions line up
    bad_templates = [int(t) for t in data.template.unique()
                     if data.pos["end"][data.template == t].unique().numel() != 1]
    check("One length per template",
          not bad_templates,
          f"templates with mixed lengths: {bad_templates or 'none'}")

    # IOI logit diff on FP32 should match Wang et al. (3.56)
    ld = summary["logit_diff"]  # logit difference
    check("IOI logit diff", 3.0 <= ld <= 4.2, f"{ld:.2f} (target 3.0-4.2, Wang: 3.56)")

    acc = summary["accuracy"]
    check("IOI accuracy", 0.9 < acc, f"{acc:.2f} (target > 0.9)")

    faithfulness = summary["faithfulness"]
    check("Faithfulness",
          0.70 <= faithfulness <= 1.05,
          f"{faithfulness:.2f} (target 0.70-1.05, Wang: ~0.87)")

    # DLA: the name movers push the answer hardest, a negative name mover pushes against it
    dla = heads["dla"]
    if dla.dim() == 3:  # [L, H, N] -> mean over prompts
        dla = dla.mean(dim=-1)

    top3 = top(dla, 3)
    name_movers = set(IOI_CIRCUIT["name mover"])
    n_nm = sum(head in name_movers for head, _ in top3)
    check("Name movers in top-3 DLA",
          n_nm >= 2,
          f"{n_nm}/3 name movers in top 3: {', '.join(f'{l}.{h}={v:.2f}' for (l, h), v in top3)} (target >= 2)")

    bottom3 = top(dla, 3, largest=False)
    negatives = {(10, 7), (11, 10)}
    check("Negative name mover in bottom-3 DLA",
          any(head in negatives for head, _ in bottom3),
          f"bottom 3: {', '.join(f'{l}.{h}={v:.2f}' for (l, h), v in bottom3)} (target: 10.7 or 11.10)")

    # self-repair: ablate the 3 name movers and the backups step up to cover for them
    backup_before = mean_of(prompts, ("ioi", "dla:backup name mover"))
    backup_after = mean_of(prompts, ("ioi", "dla_nm_ablated:backup name mover"))
    # a ratio only means something if the backups were pushing the right way to begin with
    backup_ratio = backup_after / backup_before if backup_before > 0 else float("nan")
    check("Self-repair: backups step up",
          backup_before > 0 and backup_after > 1.5 * backup_before,
          f"backup DLA {backup_before:.2f} -> {backup_after:.2f} ({backup_ratio:.2f}x, target > 1.5x)")

    # ...so the logit diff drops by less than the name movers' own contribution
    ld_drop = ld - mean_of(prompts, ("ioi", "ld_nm_ablated"))
    nm_effect = mean_of(prompts, ("ioi", "dla:name mover"))
    check("Self-repair: LD drop < half the name movers' effect",
          ld_drop < 0.5 * nm_effect,
          f"LD drop {ld_drop:.2f} vs name movers' direct effect {nm_effect:.2f} (target drop < {0.5 * nm_effect:.2f})")

    # induction: the repeated half is far easier than the random first half
    lp_first = mean_of(prompts, ("induction", "lp_first"))
    lp_second = mean_of(prompts, ("induction", "lp_second"))
    gap = lp_second - lp_first
    check("Induction: repeated half easier",
          gap > 5,
          f"log-prob {lp_first:.2f} -> {lp_second:.2f}, gap {gap:.2f} nats (target > 5)")

    # ...and patching just the induction circuit brings most of that back on the corrupted sequences
    lp_corrupt = mean_of(prompts, ("induction", "lp_corrupt"))
    lp_patch = mean_of(prompts, ("induction", "lp_circuit_patch"))
    recovery = normalized_recovery(lp_patch, lp_second, lp_corrupt)
    check("Induction: circuit patch recovers",
          recovery > 0.8,
          f"{recovery:.0%} recovered (target > 80%)")

    # Part B checks
    # Our loader vs TL's
    ref = HookedTransformer.from_pretrained("gpt2", device=cfg.device)  # reference model

    ref_logits = ref(data.tokens)       # [N, T, vocab]
    our_logits = fp_model(data.tokens)  # [N, T, vocab]

    diff = ref_logits - our_logits
    abs_diff = torch.abs(diff)
    max_diff = torch.max(abs_diff)
    max_diff = max_diff.item()

    check("Our loader vs. TransformerLens", max_diff < 1e-4, f"max |dlogit| = {max_diff:.1e} (target < 1e-4)")
    del ref, ref_logits

    # two FP32 models give identical numbers
    fp_model2 = build_model(base_hf, tok, None, cfg=cfg)
    summary2, prompts2, heads2, head_out2 = measure_condition(fp_model2, data, ind, windows, ind_circuit,
                                                              fp_head_out=head_out)

    # compares prompts and heads
    prompt_mad = max_abs_diff(prompts, prompts2)

    heads2_no_cos = {k: v for k, v in heads2.items() if k != "cos_fp"}  # cos_fp only exists in the 2nd run
    heads_mad = max_abs_diff(heads, heads2_no_cos)

    ph_max = max(prompt_mad, heads_mad)
    del fp_model2  # only its numbers are needed from here

    check("Two FP32 models give identical numbers",
          ph_max <= 1e-6,
          f"max diff = {ph_max:.1e} (target <= 1e-6)")

    # ratios are 1, cosines are 1 (1e-6 tolerance: exact == on floats fails on rounding noise alone)
    worst_dev = 0.0

    for key in summary.keys():
        dev = abs(summary2[key] / summary[key] - 1)  # how far this ratio is from 1
        if dev > worst_dev:
            worst_dev = dev

    min_cos = heads2["cos_fp"].min().item()

    check(
        "FP vs FP: ratios are 1, cosines are 1",
        worst_dev <= 1e-6 and min_cos >= 1 - 1e-6,
        f"worst |ratio - 1| = {worst_dev:.1e}, min cosine = {min_cos:.7f} (target: 1)"
    )

    # INT16 is basically FP32: rounding this fine should barely move anything
    model_16 = build_model(base_hf, tok, 16, cfg=cfg)
    summary_16, _, _, _ = measure_condition(model_16, data, ind, windows, ind_circuit)
    del model_16

    worst_dev_16, worst_key = 0.0, None
    for key in summary_16.keys():
        dev = abs(summary_16[key] / summary[key] - 1)  # how far this ratio is from 1
        if dev > worst_dev_16:
            worst_dev_16, worst_key = dev, key

    check(
        "INT16 is basically FP32",
        worst_dev_16 < 0.005,
        f"worst: {worst_key} off by {worst_dev_16:.3%} (target < 0.5%)"
    )

    # Finish: save every row, then fail loudly if anything failed
    results_dir = Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)  # creates folder if it does not exist

    with open(results_dir / "checks.json", "w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)

    n_passed = sum(row["passed"] for row in rows)
    print(f"\n{n_passed}/{len(rows)} PASS -> {results_dir / 'checks.json'}")

    # non-zero exit code = anything that runs checks.py first (a script, CI, a teammate) can tell it failed
    failed = [row["name"] for row in rows if not row["passed"]]
    if failed:
        print("FAILED: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
