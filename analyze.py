"""Turns the raw sweep rows into curves, tables and a hypothesis-by-hypothesis summary.

    python analyze.py [--quick]

Reads only <results_dir>/raw, so the analysis can be redone any number of times without re-running the sweep.
Every number is normalized to FP32 (1.0 = unchanged). CIs are paired bootstraps over prompts (the same resampled
prompts for the condition and for FP32).
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from circuits import IOI_CIRCUIT, heads_of  # noqa: E402

B = 1000  # bootstrap resamples
THRESHOLDS = (0.95, 0.9, 0.8)  # "broken" = normalized metric below 0.9 (0.95 and 0.8 as sensitivity)

# Reference palette (dataviz skill), light mode. Slots are used in order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DIVERGING = ["#184f95", "#6da7ec", "#f0efec", "#ef8a7e", "#b8302f"]  # for heatmaps, centred on 0

# Which level of the story each metric belongs to.
LEVEL = {"perplexity": "benchmark", "IOI logit diff": "behaviour", "IOI accuracy": "behaviour",
         "induction gain": "behaviour", "IOI faithfulness": "circuit", "IOI circuit patching": "circuit",
         "name-mover direct effect": "circuit", "induction circuit patching": "circuit"}

# One function per metric name in LEVEL, f(P, I) -> value. P = per-prompt arrays from one condition;
# I = None for the point estimate, or {task: [B, n] resample indices} for the bootstrap. Formulas:
#   perplexity                  1 / ppl, so the ratio to FP32 reads "fraction of FP32 quality"
#   IOI logit diff / accuracy   mean of ("ioi", "logit_diff") / ("ioi", "correct")
#   IOI faithfulness            mean ld_faith / mean logit_diff
#   IOI circuit patching        (ld_circuit_patch - ld_corrupt) / (logit_diff - ld_corrupt)
#   name-mover direct effect    mean ("ioi", "dla:name mover")
#   induction gain              lp_second - lp_first
#   induction circuit patching  (lp_circuit_patch - lp_corrupt) / (lp_second - lp_corrupt)
def _mean(P, I, task, metric):
    """Mean over prompts of one per-prompt array: a float, or [B] means (one per resample) when I is given."""
    x = P[(task, metric)]
    return x.mean() if I is None else x[I[task]].mean(axis=1)


def _recovery(P, I, task, patched, clean, corrupt):
    """Share of the clean-vs-corrupt gap that patching the circuit restores."""
    floor = _mean(P, I, task, corrupt)
    return (_mean(P, I, task, patched) - floor) / (_mean(P, I, task, clean) - floor)


METRICS: dict = {
    "perplexity": lambda P, I: 1 / np.exp(_mean(P, I, "ppl", "window_loss")),
    "IOI logit diff": lambda P, I: _mean(P, I, "ioi", "logit_diff"),
    "IOI accuracy": lambda P, I: _mean(P, I, "ioi", "correct"),
    "induction gain": lambda P, I: _mean(P, I, "induction", "lp_second") - _mean(P, I, "induction", "lp_first"),
    "IOI faithfulness": lambda P, I: _mean(P, I, "ioi", "ld_faith") / _mean(P, I, "ioi", "logit_diff"),
    "IOI circuit patching": lambda P, I: _recovery(P, I, "ioi", "ld_circuit_patch", "logit_diff", "ld_corrupt"),
    "name-mover direct effect": lambda P, I: _mean(P, I, "ioi", "dla:name mover"),
    "induction circuit patching": lambda P, I: _recovery(P, I, "induction", "lp_circuit_patch", "lp_second",
                                                         "lp_corrupt"),
}

FP32 = "fp32"  # the reference condition's folder name


# ---------- loading ----------

def load(results_dir) -> dict:
    """{condition: {"meta": summary.json, "P": {(task, metric): array}, "H": {metric: [L, H] array}}} for every
    finished condition under <results_dir>/raw."""
    conds = {}
    for summary in sorted((Path(results_dir) / "raw").glob("*/summary.json")):  # no summary.json = not finished
        d = summary.parent
        prompts = pd.read_csv(d / "prompts.csv").sort_values("idx")
        P = {key: g["value"].to_numpy(dtype=float) for key, g in prompts.groupby(["task", "metric"])}
        heads = pd.read_csv(d / "heads.csv")
        H = {m: g.pivot(index="layer", columns="head", values="value").to_numpy(dtype=float)
             for m, g in heads.groupby("metric")}
        conds[d.name] = {"meta": json.loads(summary.read_text()), "P": P, "H": H}
    return conds


def _setting(name, meta):
    """(bits, scope, control) of a condition: from its meta if run_sweep saved them, otherwise from its name
    ("b4_circuit-ioi_rtn"). FP32 counts as 32 bits."""
    if name == FP32:
        return 32, "all", "rtn"
    b, *scope, control = name.split("_")  # the scope itself may contain "_" (random_heads)
    return (int(meta.get("bits") or b[1:]), meta.get("scope") or "_".join(scope).replace("-", ":"),
            meta.get("control") or control)


# ---------- numbers ----------

def normalized_table(conds):
    """Long DataFrame: condition, bits (FP32 = 32), scope, control, metric, level, value, lo, hi.

    value = metric / FP32 metric; lo, hi = 2.5 / 97.5 percentiles of the paired bootstrap (same resampled prompts
    for the condition and FP32; fixed rng seed).
    """
    fp = conds[FP32]["P"]
    rng = np.random.default_rng(0)
    # one set of resampled prompt indices per task, shared by every condition and by FP32 (that is the pairing)
    I = {}
    for task, metric in sorted(fp):
        if task not in I:
            n = len(fp[(task, metric)])
            I[task] = rng.integers(0, n, size=(B, n))

    rows = []
    for name, cond in conds.items():
        bits, scope, control = _setting(name, cond["meta"])
        for metric, f in METRICS.items():
            value = f(cond["P"], None) / f(fp, None)
            lo, hi = np.percentile(f(cond["P"], I) / f(fp, I), [2.5, 97.5])
            rows.append({"condition": name, "bits": bits, "scope": scope, "control": control, "metric": metric,
                         "level": LEVEL[metric], "value": value, "lo": lo, "hi": hi})
    df = pd.DataFrame(rows)
    return df.sort_values(["bits", "condition"], ascending=[False, True], kind="stable", ignore_index=True)


def series(df, metric, scope="all", control="rtn"):
    """One metric across precisions, FP32 first, then falling bits."""
    keep = (df["metric"] == metric) & ((df["condition"] == FP32) | ((df["scope"] == scope) & (df["control"] == control)))
    return df[keep].sort_values("bits", ascending=False, ignore_index=True)


def crossing(s, thr, use_ci=False):
    """First bits where the value (or the whole CI, if use_ci) drops below thr; None if never."""
    below = s[s["hi" if use_ci else "value"] < thr]  # the whole CI is below thr when its upper end is
    return int(below["bits"].iloc[0]) if len(below) else None


def save_table(df, results_dir) -> Path:
    """Write the normalized table to <results_dir>/normalized.csv and return that path."""
    path = Path(results_dir) / "normalized.csv"
    df.to_csv(path, index=False)
    return path


def bit_label(b) -> str:
    """32 -> "FP32", otherwise "INT<b>"."""
    return "FP32" if int(b) == 32 else f"INT{int(b)}"


# ---------- figures (all saved to <results_dir>/figures/) ----------

LEVEL_COLOR = {"benchmark": SERIES[0], "behaviour": SERIES[1], "circuit": SERIES[2]}
MARKERS = ["o", "s", "^", "D"]
COMPENSATION = {"name mover": ("ioi", "dla:name mover"), "backup name mover": ("ioi", "dla:backup name mover"),
                "negative name mover": ("ioi", "dla:negative name mover"), "total logit diff": ("ioi", "logit_diff")}


def _style(ax, title=None, ylabel=None):
    """Recessive grid and axes on the chart surface."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def _figure(ncols, width=5.2, height=4.4):
    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols, height), squeeze=False, layout="constrained",
                             facecolor=SURFACE)
    return fig, list(axes[0])


def _bits_axis(ax, bits):
    """Evenly spaced bit sizes, FP32 on the left, falling to the right. Returns {bits: x}."""
    bits = sorted(set(int(b) for b in bits), reverse=True)
    ax.set_xticks(range(len(bits)), [bit_label(b) for b in bits])
    ax.set_xlim(-0.3, len(bits) - 0.7)
    ax.set_xlabel("weight precision", color=INK_2, fontsize=9)
    return {b: i for i, b in enumerate(bits)}


def _line(ax, x, s, label, color, marker="o", linestyle="-"):
    """One normalized series with its CI as a light band."""
    xs = [x[int(b)] for b in s["bits"]]
    ax.fill_between(xs, s["lo"], s["hi"], color=color, alpha=0.15, linewidth=0)
    ax.plot(xs, s["value"], color=color, linewidth=2, marker=marker, markersize=6, linestyle=linestyle,
            markeredgecolor=SURFACE, markeredgewidth=1, label=label)


def _threshold(ax, t=0.9):
    ax.axhline(t, color=INK_2, linestyle="--", linewidth=1, zorder=1)
    # bottom-left, under the line: every series starts at 1.0 on the left, so nothing is drawn there
    ax.annotate(f"{t:.0%} of FP32", (0, t), xycoords=("axes fraction", "data"), xytext=(4, -4),
                textcoords="offset points", ha="left", va="top", fontsize=8, color=INK_2)


def _ylim(ax, frames):
    """Fit the values and their CIs, but let a CI stick out at most 0.25 past the values (a ratio whose FP32
    denominator is near 0 can have a huge CI that would flatten every other series)."""
    frames = [f for f in frames if len(f)]
    vlo = min([0.0] + [f["value"].min() for f in frames])
    vhi = max([1.05] + [f["value"].max() for f in frames])
    lo = max(vlo - 0.25, min([vlo] + [f["lo"].min() for f in frames]))
    hi = min(vhi + 0.25, max([vhi] + [f["hi"].max() for f in frames]))
    ax.set_ylim(lo - 0.05, hi + 0.05)


def _legend(fig, axes, ncol):
    """One legend under the panels, so it never sits on the data."""
    handles, labels = {}, []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h
                labels.append(l)
    fig.legend([handles[l] for l in labels], labels, loc="outside lower center", ncol=ncol, frameon=False,
               fontsize=9, labelcolor=INK)


def _save(fig, out, name) -> Path:
    path = Path(out) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def fig_levels(df, out):
    """fig1_three_levels.png: benchmark vs behaviour vs circuit metrics against bits, IOI and induction panels,
    with a dashed 90% line."""
    panels = {"IOI (name puzzle)": ["perplexity", "IOI logit diff", "IOI accuracy", "IOI faithfulness",
                                    "IOI circuit patching", "name-mover direct effect"],
              "Induction (copying)": ["perplexity", "induction gain", "induction circuit patching"]}
    fig, axes = _figure(2)
    for ax, (title, metrics) in zip(axes, panels.items()):
        _style(ax, title, "fraction of FP32")
        frames = [series(df, m) for m in metrics]
        x = _bits_axis(ax, pd.concat(frames)["bits"])
        seen = {}
        for m, s in zip(metrics, frames):
            level = LEVEL[m]
            k = seen[level] = seen.get(level, -1) + 1
            _line(ax, x, s, f"{m} ({level})", LEVEL_COLOR[level], MARKERS[k], ["-", "--", ":"][k % 3])
        _threshold(ax)
        _ylim(ax, frames)
    _legend(fig, axes, ncol=3)
    return _save(fig, out, "fig1_three_levels.png")


def _rtn_all(conds):
    """[(bits, name)] for FP32 and every scope-"all" RTN condition, FP32 first then falling bits."""
    rows = [(_setting(n, c["meta"]), n) for n, c in conds.items()]
    return sorted([(s[0], n) for s, n in rows if s[1] == "all" and s[2] == "rtn"], reverse=True)


def _mean_ci(x):
    """Mean of per-prompt values and a 95% normal-approximation half-width."""
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def fig_compensation(conds, out):
    """fig2_compensation.png: direct effect of name movers, backups, negative name movers and total logit diff
    against bits. Question: do the backups take over as precision falls?"""
    fig, axes = _figure(1, width=7.2)
    ax = axes[0]
    _style(ax, "Do the backup name movers take over?", "direct effect on logit diff (mean over prompts)")
    runs = _rtn_all(conds)
    x = _bits_axis(ax, [b for b, _ in runs])
    for (label, key), color, marker in zip(COMPENSATION.items(), SERIES, MARKERS):
        pts = [(x[b], *_mean_ci(conds[n]["P"][key])) for b, n in runs if key in conds[n]["P"]]
        if not pts:
            continue
        xs, m, h = map(np.array, zip(*pts))
        ax.fill_between(xs, m - h, m + h, color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, m, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor=SURFACE,
                label=label)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    _legend(fig, axes, ncol=4)
    return _save(fig, out, "fig2_compensation.png")


def fig_scopes(df, out):
    """fig3_scopes.png: IOI logit diff and induction gain for all / circuit only / everything except circuit /
    random heads. Question: is the damage local to the circuit or inherited from elsewhere?"""
    panels = {"IOI logit diff": ("ioi", "IOI circuit"), "induction gain": ("induction", "copying circuit")}
    fig, axes = _figure(2)
    for ax, (metric, (task, circuit)) in zip(axes, panels.items()):
        _style(ax, metric, "fraction of FP32")
        roles = {"all heads": "all", "circuit only": f"circuit:{task}", "everything except circuit": f"rest:{task}",
                 "26 random heads": "random_heads"}
        frames = {r: series(df, metric, scope=s) for r, s in roles.items()}
        x = _bits_axis(ax, pd.concat(frames.values())["bits"])
        for (role, s), color, marker in zip(frames.items(), SERIES, MARKERS):
            if len(s) > 1:  # FP32 alone means this scope was not run
                _line(ax, x, s, role, color, marker)
        ax.set_title(f"{metric}\n(circuit = {circuit})", color=INK, fontsize=11, loc="left")
        _threshold(ax)
        _ylim(ax, list(frames.values()))
    _legend(fig, axes, ncol=4)
    return _save(fig, out, "fig3_scopes.png")


def fig_controls(df, out):
    """fig4_controls.png: rounding vs matched noise vs sign-flipped rounding error, for perplexity, IOI logit diff
    and faithfulness. Question: is it rounding specifically, or any change of the same size?"""
    controls = {"rtn": "rounding (RTN)", "noise": "matched random noise", "signflip": "sign-flipped rounding error"}
    fig, axes = _figure(3, width=4.6)
    for ax, metric in zip(axes, ["perplexity", "IOI logit diff", "IOI faithfulness"]):
        _style(ax, metric, "fraction of FP32")
        frames = {c: series(df, metric, control=c) for c in controls}
        x = _bits_axis(ax, pd.concat(frames.values())["bits"])
        for (c, s), color, marker in zip(frames.items(), SERIES, MARKERS):
            if len(s) > 1:
                _line(ax, x, s, controls[c], color, marker)
        _threshold(ax)
        _ylim(ax, list(frames.values()))
    _legend(fig, axes, ncol=3)
    return _save(fig, out, "fig4_controls.png")


def _head_name(head) -> str:
    return f"{head[0]}.{head[1]}"


def geometry_frame(conds, cond, min_dla=0.1):
    """One row per head with |FP32 DLA| >= min_dla: head, group (name mover / backup / other), cos to FP32,
    DLA ratio quantized / FP32, FP32 DLA."""
    group = {h: "name mover" for h in IOI_CIRCUIT["name mover"]} | {h: "backup" for h in IOI_CIRCUIT["backup name mover"]}
    fp, q = conds[FP32]["H"]["dla"], conds[cond]["H"]
    rows = [{"head": _head_name((l, h)), "group": group.get((l, h), "other"), "cos": q["cos_fp"][l, h],
             "dla_ratio": q["dla"][l, h] / fp[l, h], "fp32_dla": fp[l, h]}
            for l in range(fp.shape[0]) for h in range(fp.shape[1]) if abs(fp[l, h]) >= min_dla]
    return pd.DataFrame(rows, columns=["head", "group", "cos", "dla_ratio", "fp32_dla"])


def fig_geometry(conds, cond, out):
    """fig5_geometry_vs_causality_<cond>.png: scatter of cosine (looks the same?) vs DLA ratio (works the same?).
    Returns the geometry_frame."""
    frame = geometry_frame(conds, cond)
    fig, axes = _figure(1, width=6.4, height=5.2)
    ax = axes[0]
    bits = _setting(cond, conds[cond]["meta"])[0]
    _style(ax, f"Looks the same vs works the same ({bit_label(bits)})", "direct effect, rounded / FP32")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axhline(1, color=INK_2, linestyle="--", linewidth=1, zorder=1)
    for g, color in zip(["other", "backup", "name mover"], [INK_2, SERIES[1], SERIES[0]]):
        sub = frame[frame["group"] == g]
        ax.scatter(sub["cos"], sub["dla_ratio"], s=48 if g != "other" else 28, color=color,
                   edgecolor=SURFACE, linewidth=1.5, alpha=0.9 if g != "other" else 0.6,
                   label={"other": "other heads", "backup": "backup name movers", "name mover": "name movers"}[g])
    ax.set_xlabel("cosine of head output to FP32", color=INK_2, fontsize=9)
    _legend(fig, axes, ncol=3)
    _save(fig, out, f"fig5_geometry_vs_causality_{cond}.png")
    return frame


def fig_where(conds, cond, out):
    """fig6_where_it_went_<cond>.png: 144-head patching maps for FP32, the condition and their difference, with the
    26 circuit heads boxed. Returns the 5 biggest gains outside the circuit."""
    fp, q = conds[FP32]["H"]["patch"], conds[cond]["H"]["patch"]
    diff = q - fp
    cmap = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    bits = _setting(cond, conds[cond]["meta"])[0]
    fig, axes = _figure(3, width=4.4, height=4.4)
    vmax = np.abs(np.concatenate([fp.ravel(), q.ravel()])).max() or 1.0
    dmax = np.abs(diff).max() or 1.0
    circuit = heads_of(IOI_CIRCUIT)
    for ax, (title, m, v) in zip(axes, [("FP32", fp, vmax), (bit_label(bits), q, vmax),
                                        (f"{bit_label(bits)} - FP32", diff, dmax)]):
        im = ax.imshow(m, cmap=cmap, vmin=-v, vmax=v, origin="upper", aspect="equal")
        for l, h in circuit:
            ax.add_patch(Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.2))
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xticks(range(0, m.shape[1], 2))
        ax.set_yticks(range(0, m.shape[0], 2))
        ax.set_xlabel("head", color=INK_2, fontsize=9)
        ax.set_ylabel("layer", color=INK_2, fontsize=9)
        ax.tick_params(colors=INK_2, labelsize=8)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.85, pad=0.02)
        cb.ax.tick_params(colors=INK_2, labelsize=8)
        cb.set_label("change in recovery" if m is diff else "logit-diff recovery from patching the head",
                     color=INK_2, fontsize=8)
    fig.suptitle("Activation patching per head (boxed = 26 IOI circuit heads)", color=INK, fontsize=11)
    _save(fig, out, f"fig6_where_it_went_{cond}.png")
    inside = set(circuit)
    rows = [{"head": _head_name((l, h)), "fp32": fp[l, h], "quantized": q[l, h], "gain": diff[l, h]}
            for l in range(fp.shape[0]) for h in range(fp.shape[1]) if (l, h) not in inside]
    return pd.DataFrame(rows).nlargest(5, "gain").reset_index(drop=True)


# ---------- text summary ----------

def _ci(r) -> str:
    return f"{r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"


def _row(df, metric, bits, scope="all", control="rtn"):
    """The table row for one metric at one setting, or None if that setting was not run."""
    s = series(df, metric, scope, control)
    s = s[s["bits"] == bits]
    return s.iloc[0] if len(s) else None


def _overlap(a, b) -> bool:
    return a["lo"] <= b["hi"] and b["lo"] <= a["hi"]


def _h1(df, t, behaviour=False):
    """(verdict, [lines]) for H1 at threshold t."""
    metrics = [m for m, lv in LEVEL.items() if lv == ("behaviour" if behaviour else "circuit")]
    ppl = series(df, "perplexity").set_index("bits")
    lines, strong, weak = [], [], []
    for b in ppl.index:
        if b == 32 or ppl.loc[b, "value"] < t:
            continue
        hits = {m: _row(df, m, b) for m in metrics}
        clear = [m for m, r in hits.items() if r is not None and r["hi"] < t]
        point = [m for m, r in hits.items() if r is not None and r["value"] < t and m not in clear]
        if clear:
            strong.append(b)
        elif point:
            weak.append(b)
        if clear or point:
            lines.append(f"    {bit_label(b)}: perplexity {_ci(ppl.loc[b])} intact; "
                         + "; ".join(f"{m} {_ci(hits[m])}{' (clearly)' if m in clear else ''}" for m in clear + point))
    verdict = ("SUPPORTED" if strong else "WEAKLY SUPPORTED" if weak else "NOT SUPPORTED")
    return verdict, lines


def _h2(df, first, second, t):
    """(verdict, line): does `first` (induction) cross t at a higher bit size than `second` (IOI)?"""
    sa, sb = series(df, first), series(df, second)
    ca, cb = crossing(sa, t), crossing(sb, t)
    msg = f"{first} first < {t:.2f} at {bit_label(ca) if ca else 'never'}, {second} at {bit_label(cb) if cb else 'never'}"
    if ca is None and cb is None:
        return "INCONCLUSIVE", msg
    if cb is None or (ca is not None and ca > cb):
        return "SUPPORTED", msg
    if ca is None or cb > ca:
        return "CONTRADICTED", msg
    a, b = _row(df, first, ca), _row(df, second, ca)
    msg += f"; tie at {bit_label(ca)}: {first} {_ci(a)} vs {second} {_ci(b)}"
    if _overlap(a, b):
        return "INCONCLUSIVE", msg + " (CIs overlap)"
    return ("SUPPORTED" if a["value"] < b["value"] else "CONTRADICTED"), msg


def _loss(df, metric, bits, scope):
    """(L, lo, hi) with L = 1 - normalized value, or None if not run."""
    r = _row(df, metric, bits, scope)
    return None if r is None else (1 - r["value"], 1 - r["hi"], 1 - r["lo"])


def _h3(df, metric, task, bits):
    """[lines] for H3 at one bit size; the first line holds the verdict."""
    scopes = ["all", f"circuit:{task}", f"rest:{task}"] + (["random_heads"] if task == "ioi" else [])
    L = {s: _loss(df, metric, bits, s) for s in scopes}
    body = [f"      L({s}) = {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" if v else f"      L({s}) = not run"
            for s, v in L.items()]
    c, r = L[f"circuit:{task}"], L[f"rest:{task}"]
    if c is None or r is None:
        return [f"    {bit_label(bits)}, {metric}: NOT RUN"] + body
    apart = lambda a, b: a[1] > b[2] or b[1] > a[2]  # noqa: E731  (CIs do not overlap)
    rnd = L.get("random_heads")
    if c[0] > r[0] and rnd is not None and c[0] > rnd[0] and apart(c, rnd):
        verdict = "LOCAL"
    elif r[0] > c[0] and apart(r, c):
        verdict = "INHERITED"
    else:
        verdict = "MIXED"
    if task != "ioi":
        verdict += " (no size-matched random control for this circuit)"
    if L["all"] is not None:
        body.append(f"      interaction L(all) - L(circuit) - L(rest) = {L['all'][0] - c[0] - r[0]:+.3f}")
    return [f"    {bit_label(bits)}, {metric}: {verdict}"] + body


def summarize(df, conds, out):
    """Write and print summary.txt:
    - normalized metric table (scope all, RTN) with CIs
    - where each metric first crosses each threshold
    - H1: precisions where a circuit metric < 0.9 while perplexity >= 0.9
    - H2: which breaks first, induction gain or IOI logit diff
    - compensation: direct effect by class at each bits
    - H3: IOI logit-diff loss for all / circuit-only / rest-only / random heads, and all - circuit - rest
    - controls: rtn vs noise vs signflip
    """
    main_t = 0.9
    W = []

    W.append("== Normalized metrics (scope all, RTN): value [95% paired-bootstrap CI], 1.0 = FP32 ==")
    for m in METRICS:
        s = series(df, m)
        W.append(f"  {m} ({LEVEL[m]})")
        W += [f"    {bit_label(r['bits']):>6}  {_ci(r)}" for _, r in s.iterrows()]

    W.append("\n== First bit size below each threshold (value / whole CI); '-' = never ==")
    W.append(f"  {'metric':<28}" + "".join(f"{f'< {t:.2f}':>16}" for t in THRESHOLDS))
    for m in METRICS:
        s = series(df, m)
        cells = []
        for t in THRESHOLDS:
            v, c = crossing(s, t), crossing(s, t, use_ci=True)
            cells.append(f"{(bit_label(v) if v else '-') + ' / ' + (bit_label(c) if c else '-'):>16}")
        W.append(f"  {m:<28}" + "".join(cells))

    W.append(f"\n== H1 decoupling: a circuit metric broken while perplexity is intact (main t = {main_t}) ==")
    for t in (main_t,) + tuple(x for x in THRESHOLDS if x != main_t):
        verdict, lines = _h1(df, t)
        W.append(f"  t = {t:.2f}{' (main)' if t == main_t else ''}: {verdict}")
        W += lines
    verdict, lines = _h1(df, main_t, behaviour=True)
    W.append(f"  reported only: behaviour metrics in place of circuit metrics, t = {main_t}: {verdict}")
    W += lines

    W.append("\n== H2 structure: does induction break before IOI? ==")
    for first, second, tag in [("induction gain", "IOI logit diff", "main"),
                               ("induction circuit patching", "IOI circuit patching", "second")]:
        for t in (main_t,) + tuple(x for x in THRESHOLDS if x != main_t):
            verdict, msg = _h2(df, first, second, t)
            W.append(f"  {tag}, t = {t:.2f}: {verdict}  ({msg})")

    W.append("\n== Compensation: mean direct effect by class (scope all, RTN), raw logit units ==")
    runs = _rtn_all(conds)
    W.append(f"  {'class':<22}" + "".join(f"{bit_label(b):>9}" for b, _ in runs))
    for label, key in COMPENSATION.items():
        W.append(f"  {label:<22}" + "".join(
            f"{conds[n]['P'][key].mean():>9.3f}" if key in conds[n]["P"] else f"{'-':>9}" for _, n in runs))

    W.append("\n== H3 local vs inherited: loss L = 1 - normalized value [CI]; main test 4 bits, second 3 bits ==")
    for metric, task in [("IOI logit diff", "ioi"), ("induction gain", "induction")]:
        for bits in (4, 3):
            W += _h3(df, metric, task, bits)

    W.append("\n== Controls (scope all): rounding vs matched noise vs sign-flipped rounding error ==")
    bits = sorted({b for b in df["bits"] if b != 32}, reverse=True)
    for m in ["perplexity", "IOI logit diff", "IOI faithfulness"]:
        W.append(f"  {m}")
        for b in bits:
            cells = [(c, _row(df, m, b, control=c)) for c in ("rtn", "noise", "signflip")]
            W.append(f"    {bit_label(b):>6}  " + "   ".join(f"{c} {_ci(r)}" for c, r in cells if r is not None))

    text = "\n".join(W) + "\n"
    path = Path(out) / "summary.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text)
    return path


def _spearman(a, b) -> float:
    """Spearman rank correlation (Pearson on ranks), so no scipy is needed."""
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def main():
    """load -> normalized_table (save normalized.csv) -> fig1-4 -> summarize. Then for each bits <= 5: fig5 plus a
    Spearman(cos, |DLA ratio - 1|) line and the heads that look the same but act differently, and fig6."""
    import config

    cfg = config.from_args(__doc__)
    results = Path(cfg.results_dir)
    conds = load(results)
    df = normalized_table(conds)
    save_table(df, results)
    figs = results / "figures"
    fig_levels(df, figs)
    fig_compensation(conds, figs)
    fig_scopes(df, figs)
    fig_controls(df, figs)
    summary = summarize(df, conds, results)

    extra = ["\n== Geometry vs causality and where the patching effect went (scope all, RTN, <= 5 bits) =="]
    for bits, name in _rtn_all(conds):
        if bits > 5:
            continue
        if "cos_fp" in conds[name]["H"]:
            g = fig_geometry(conds, name, figs)
            rho = _spearman(g["cos"], (g["dla_ratio"] - 1).abs())
            off = (g["dla_ratio"] - 1).abs()
            same = g[(g["cos"] >= 0.95) & (off > 0.2)].assign(off=off).nlargest(10, "off")
            extra.append(f"  {bit_label(bits)}: Spearman(cos, |DLA ratio - 1|) = {rho:+.3f} over {len(g)} heads")
            extra.append(f"    look the same (cos >= 0.95) but act differently (DLA off by > 20%), "
                         f"{((g['cos'] >= 0.95) & (off > 0.2)).sum()} heads, the 10 furthest off: "
                         + (", ".join(f"{r.head} ({r.group}, cos {r.cos:.3f}, ratio {r.dla_ratio:.2f})"
                                      for r in same.itertuples()) or "none"))
        if "patch" in conds[name]["H"] and "patch" in conds[FP32]["H"]:
            top = fig_where(conds, name, figs)
            extra.append("    biggest patching gains outside the circuit: "
                         + ", ".join(f"{r.head} {r.gain:+.3f}" for r in top.itertuples()))
    text = "\n".join(extra) + "\n"
    with open(summary, "a") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
