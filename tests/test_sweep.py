"""Exercise the sweep without downloading GPT-2 weights or WikiText."""
import json
import sys

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from transformer_lens import HookedTransformer, HookedTransformerConfig
from transformer_lens.pretrained.weight_conversions.gpt2 import convert_gpt2_weights

import analyze
import quantize
import run_sweep as sweep
from tasks import IOIData, InductionData


def test_full_schedule(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_sweep.py"])
    rows = list(sweep.conditions(sweep.from_args("test")))
    assert len({name for name, *_ in rows}) == len(rows) == 49
    assert rows[0] == ("fp32", None, "all", "rtn")


def test_quick_and_resume(tmp_path, monkeypatch):
    torch.manual_seed(42)
    cfg = HookedTransformerConfig(n_layers=12, n_heads=12, d_model=24, d_head=2, n_ctx=16,
                                  d_vocab=32, act_fn="gelu_new", device="cpu")
    base = GPT2LMHeadModel(GPT2Config(n_layer=12, n_head=12, n_embd=24, n_positions=16, vocab_size=32)).eval()
    tokens = torch.tensor([[0, 1, 2, 3, 2, 4], [0, 3, 4, 5, 4, 6]])
    pos = {k: torch.full((2,), v) for k, v in {"end": 5, "IO": 1, "S1": 2, "S2": 4, "S1+1": 3}.items()}
    flipped = tokens.clone()
    flipped[:, 4] = tokens[:, 1]
    data = IOIData(["a", "b"], tokens, flipped, tokens + 5, tokens[:, 1], tokens[:, 2],
                   pos, torch.tensor([0, 0]), torch.tensor([False, False]))
    ind = InductionData(torch.tensor([[0, 1, 2, 1, 2]]), torch.tensor([[0, 1, 2, 3, 4]]), 2)
    monkeypatch.setattr(sweep, "setup", lambda conf: (None, base, data, ind, tokens))
    monkeypatch.setattr(sweep, "select_induction_circuit", lambda *args: {"induction": [(5, 1)],
                                                                         "previous token": [(2, 2), (4, 11)]})
    monkeypatch.setattr(quantize, "D_HEAD", cfg.d_head)

    def load_tiny(hf, tokenizer, device):
        model = HookedTransformer(cfg)
        model.load_state_dict(convert_gpt2_weights(hf, cfg), strict=False)
        return model.eval()

    monkeypatch.setattr(quantize, "load_tl", load_tiny)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_sweep.py", "--quick"])
    sweep.main()
    root = tmp_path / "results_quick"
    results = analyze.load(root)
    assert len(results) == 17
    assert results["fp32"]["H"]["patch"].shape == (12, 12)
    assert results["b4_all_rtn"]["H"]["cos_fp"].shape == (12, 12)
    assert "patch" not in results["b4_all_noise"]["H"]
    assert len(results["fp32"]["P"]["ioi", "dla_nm_ablated:name mover"]) == len(tokens)
    raw = root / "raw"
    stamps = {p: p.stat().st_mtime_ns for p in raw.glob("*/*")}
    marker = raw / "b4_all_noise" / "summary.json"
    marker.unlink()
    sweep.main()
    assert marker.is_file()
    assert all(p.stat().st_mtime_ns == t for p, t in stamps.items() if p.parent != marker.parent)
    with monkeypatch.context() as guarded:
        def unexpected_setup(cfg):
            raise AssertionError("A completed run should skip setup")

        guarded.setattr(sweep, "setup", unexpected_setup)
        sweep.main()
        # a results folder started before a setting existed still resumes (the setting takes its default)
        config_file = root / "config.json"
        saved = json.loads(config_file.read_text())
        del saved["data_dir"], saved["previous_token_411_only"]
        config_file.write_text(json.dumps(saved))
        sweep.main()

    monkeypatch.setattr(sys, "argv", ["run_sweep.py", "--quick", "--previous-token-411-only"])
    sweep.main()
    variant = tmp_path / "results_quick_prev411"
    assert json.loads((variant / "induction_heads.json").read_text()) == {"induction": [[5, 1]],
                                                                          "previous token": [[4, 11]]}
    assert set(analyze.load(variant)) == {"fp32", "b4_circuit-induction_rtn", "b8_circuit-induction_rtn",
                                          "b4_rest-induction_rtn", "b8_rest-induction_rtn"}
    assert len(json.loads((root / "induction_heads.json").read_text())["previous token"]) == 2

    monkeypatch.setattr(sys, "argv", ["run_sweep.py", "--quick", "--previous-token-411-only", "--results-dir", str(root)])
    with pytest.raises(ValueError, match="Configuration differs"):
        sweep.main()
