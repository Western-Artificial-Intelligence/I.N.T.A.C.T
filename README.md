# I.N.T.A.C.T. — skeleton

Do the circuits interpretability found in GPT-2 small (IOI, induction) still do their job after the weights are
rounded to fewer bits? Full plan: `I.N.T.A.C.T (1).pdf`.

This is a **skeleton**: every file, function name, input/output and spec is in place, and every body is
`raise NotImplementedError`. Each function's docstring is its ticket spec. The tests in `tests/` say what "done"
means. A working version of everything (the 2026-10-22 pilot, with its results) is kept outside this folder in
`../I.N.T.A.C.T_pilot_backup_2026-11-05/` for reference.

## Setup (once)

Needs Python 3.12. Keep the version pins in `requirements.txt` (`numpy<2`, `pyarrow<21`, `datasets<4`):
newer versions clash with each other and with transformer-lens 2.16.1.

Mac / Linux, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Windows (PowerShell or Git Bash), no uv needed:

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install -r requirements.txt
```

Check it worked: `python -c "import transformer_lens"` with the venv's python should print nothing.

On Windows, use `.venv/Scripts/python` wherever the commands below say `.venv/bin/python`.

## Run, in this order (once built)

```bash
.venv/bin/python -m pytest -q        # 21 unit tests: all fail until their functions are built
.venv/bin/python checks.py           # the gate: must print 15/15 PASS before anything else
.venv/bin/python run_sweep.py        # 49 conditions -> results/raw/ (resumable)
.venv/bin/python analyze.py          # tables + figures -> results/summary.txt, results/figures/
```

Run a smoke test with `.venv/bin/python run_sweep.py --quick`. It writes 17 settings to `results_quick/raw/`.
Repeat the command to resume. The runner skips each setting with a finished `summary.json`.

For the pre-registered copying check, add `--previous-token-411-only`. The runner measures FP32 and the
`circuit:induction` and `rest:induction` settings with 4.11 as the sole previous-token head. These results go
to `results_prev411/` (or `results_quick_prev411/` with `--quick`). Use `--results-dir PATH` for another destination.

## Files, in build order

| File | Job | Done when |
|---|---|---|
| `config.py` | every setting that changes between runs | `from_args` works |
| `tasks.py` | IOI prompts + flipped / ABC twins, repeated-token sequences, all from a seed | `tests/test_tasks.py` passes |
| `circuits.py` | the watch list: 26 IOI heads by class; induction heads selected by score on FP32 | used by quantize / patching tests |
| `quantize.py` | the rounder: weight-only per-channel RTN, scopes, noise controls | `tests/test_quantize.py` passes |
| `metrics.py` | perplexity, logit diff, induction log-prob, per-head direct effect, attention, faithfulness, geometry | patching tests pass |
| `patching.py` | activation patching: circuit sets and the 144-head map | `tests/test_patching.py` passes |
| `run_sweep.py` | the loop, one fresh model per condition | `--quick` writes results_quick/raw/ |
| `checks.py` | reproduce published numbers, prove the pipeline invents no drift | 15/15 PASS |
| `analyze.py` | normalize to FP32, bootstrap CIs, threshold crossings, figures, hypothesis summary | figures + summary.txt |
| `PREDICTIONS.md` | hypotheses, dated before the first compressed run | already written |
