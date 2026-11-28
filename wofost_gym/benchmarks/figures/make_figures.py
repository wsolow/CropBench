"""Figures and summary table for the simulator-throughput section of the paper.

Usage (from wofost_gym/):  python benchmarks/figures/make_figures.py

Reads the profiler output written by benchmarks/profile_env.py:
  benchmarks/results/<device>/<model>[_large].md   (gb300, h100)
  benchmarks/PROFILE.md                            (RTX 4070 laptop, default model)
and writes, next to this script,
  throughput.{pdf,png}        field-days/s vs batch size: one config across devices; six configs on GB300
  time_to_million.{pdf,png}   wall-clock time to simulate one million field-seasons per device
  step_time.{pdf,png}         ms per simulated day vs batch size
  reset_share.{pdf,png}       share of time spent in per-field resets (rolling run)
  peak_bars.{pdf,png}         peak throughput per configuration and GPU, labelled with speedup over PCSE
  SUMMARY.md                  peak throughput, speedup over scalar PCSE, per-config step cost

Throughput is simulated field-days per second = N * 1000 / (ms per step).
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RESULTS = BENCH / "results"

MODELS = [
    "Wofost81_PP",
    "Wofost81_WLP_CWB",
    "Wofost81_NWLP_CWB_CNB",
    "Wofost81_WLP_MLWB",
    "Wofost81_NWLP_MLWB_CNB",
    "Wofost81_NWLP_MLWB_SNOMIN",
]
SHORT = {m: m.removeprefix("Wofost81_") for m in MODELS}
CNB = "Wofost81_NWLP_CWB_CNB"  # the one configuration profiled on every device
DEVICES = {"gb300": "GB300", "h100": "H100", "rtx4070": "RTX 4070 laptop"}

# Scalar PCSE 6.1.0, one field on one CPU core: about 2.4 s for a 365-day season on a laptop.
# Re-time on the H100 node before the camera-ready; the figures mark it as approximate.
PCSE_SEASON_S = 2.4
PCSE_FIELD_DAYS_PER_S = 365 / PCSE_SEASON_S

# --- palette (NVIDIA) ----------------------------------------------------------------------
SILVER, SILVER_CHALICE, GRAY, DOVE_GRAY, MINE_SHAFT = "#E0E0E0", "#A7A7A7", "#757575", "#4B4B4B", "#313131"
JONQUIL, INCH_WORM, NVGREEN, LIMEADE, DEEP_FIR = "#CFFF40", "#BFF230", "#76B900", "#3F8500", "#265600"

DEV_COLOR = {"gb300": DEEP_FIR, "h100": NVGREEN, "rtx4070": INCH_WORM, "cpu": GRAY, "pcse": SILVER_CHALICE}
# classic soil in grays, layered soil in greens
MODEL_COLOR = dict(zip(MODELS, [SILVER_CHALICE, GRAY, MINE_SHAFT, INCH_WORM, NVGREEN, DEEP_FIR]))
INK, GRID, AXIS, PANEL = "#1a1a1a", "#dfe4d2", "#b5b5b5", "#f3f6ec"  # PANEL: pale green axes background
EDGE = dict(edgecolor=MINE_SHAFT, linewidth=0.5)

# --- parsing -------------------------------------------------------------------------------

STEP_ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*(cpu eager|cuda eager|cuda graph)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|")
ROLL_ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*(cpu eager|cuda eager|cuda graph)\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*(\d+)%")


def parse(path: Path):
    """Return ({(mode, N): ms per step}, {(mode, N): reset share in %}) from one profile file."""
    steps, resets, section = {}, {}, ""
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            section = line
            continue
        if section.startswith("## Step time") and (m := STEP_ROW.match(line)):
            steps[(m[2], int(m[1]))] = float(m[5])
        elif section.startswith("## Rolling") and (m := ROLL_ROW.match(line)):
            resets[(m[2], int(m[1]))] = int(m[7])
    return steps, resets


def load():
    """data[device][model] = {"step": {(mode, N): ms}, "reset": {(mode, N): %}}"""
    data = {}
    for dev in ("gb300", "h100"):
        data[dev] = {}
        for model in MODELS:
            step, reset = {}, {}
            for suffix in ("", "_large"):
                f = RESULTS / dev / f"{model}{suffix}.md"
                if f.exists():
                    s, r = parse(f)
                    step.update(s)
                    reset.update(r)
            if step:
                data[dev][model] = {"step": step, "reset": reset}
    laptop = BENCH / "PROFILE.md"
    if laptop.exists():
        s, r = parse(laptop)
        data["rtx4070"] = {CNB: {"step": s, "reset": r}}
    return data


def series(rows, mode):
    """(Ns, field-days/s) for one mode, sorted by N."""
    pts = sorted((n, n * 1000 / ms) for (m, n), ms in rows.items() if m == mode)
    return [p[0] for p in pts], [p[1] for p in pts]


def peak(rows, mode="cuda graph"):
    xs, ys = series(rows, mode)
    i = max(range(len(ys)), key=ys.__getitem__)
    return xs[i], ys[i]


# --- shared styling ------------------------------------------------------------------------

XTICKS = [4**k for k in range(10)]
XLABELS = ["1", "4", "16", "64", "256", "1k", "4k", "16k", "65k", "262k"]


def fmt_si(v, _):
    return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"


def human_time(s):
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.0f} days"


def base(ax, title):
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK)
    ax.set_facecolor(PANEL)
    ax.set_axisbelow(True)  # grid behind bars and lines
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=DOVE_GRAY, labelsize=7.5)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)


def logx(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XLABELS)
    ax.xaxis.set_minor_locator(LogLocator(base=2, subs=(1.0,), numticks=20))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.7, 4e5)
    ax.set_xlabel("fields in batch, N")
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)


def line(ax, xs, ys, color, label, dashed=False):
    ax.plot(xs, ys, color=color, linewidth=1.8, linestyle="--" if dashed else "-", marker="o", markersize=3.6,
            markeredgecolor=MINE_SHAFT, markeredgewidth=0.4, label=label)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)


# --- figures -------------------------------------------------------------------------------


def fig_throughput(d):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax in (ax1, ax2):
        ax.set_yscale("log")
        ax.set_ylim(30, 8e7)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_si))
        ax.axhline(PCSE_FIELD_DAYS_PER_S, color=DOVE_GRAY, linestyle=":", linewidth=1)
        logx(ax)

    for dev in ("gb300", "h100", "rtx4070"):
        line(ax1, *series(d[dev][CNB]["step"], "cuda graph"), DEV_COLOR[dev], DEVICES[dev])
    line(ax1, *series(d["h100"][CNB]["step"], "cpu eager"), DEV_COLOR["cpu"], "CPU, 112 threads", dashed=True)
    ax1.text(3e3, PCSE_FIELD_DAYS_PER_S / 1.9, "scalar PCSE, 1 core (approx.)", color=DOVE_GRAY, fontsize=6.5)
    ax1.legend(loc="upper left", frameon=False, fontsize=7, title="CUDA graph unless noted", title_fontsize=7)
    base(ax1, "a   NWLP_CWB_CNB across devices")
    ax1.set_ylabel("simulated field-days / s")

    for m in MODELS:
        line(ax2, *series(d["gb300"][m]["step"], "cuda graph"), MODEL_COLOR[m], SHORT[m])
    n, v = peak(d["gb300"]["Wofost81_PP"]["step"])
    ax2.annotate(f"{v / 1e6:.1f}M field-days/s\n{v / PCSE_FIELD_DAYS_PER_S / 1000:.0f},000x PCSE", xy=(n, v),
                 xytext=(4e3, 2.2e7), fontsize=6.8, color=INK,
                 arrowprops=dict(arrowstyle="-", color=DOVE_GRAY, linewidth=0.7))
    ax2.legend(loc="upper left", frameon=False, fontsize=7, handlelength=1.6)
    base(ax2, "b   six WOFOST 8.1 configs, GB300")
    save(fig, "throughput")


def fig_time_to_million(d):
    field_days = 1e6 * 365
    rows = [
        ("scalar PCSE, 1 core", PCSE_FIELD_DAYS_PER_S, DEV_COLOR["pcse"]),
        ("batched engine, CPU (112 threads)", peak(d["h100"][CNB]["step"], "cpu eager")[1], DEV_COLOR["cpu"]),
        ("RTX 4070 laptop", peak(d["rtx4070"][CNB]["step"])[1], DEV_COLOR["rtx4070"]),
        ("H100", peak(d["h100"][CNB]["step"])[1], DEV_COLOR["h100"]),
        ("GB300", peak(d["gb300"][CNB]["step"])[1], DEV_COLOR["gb300"]),
    ]
    secs = [field_days / r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    ax.barh([r[0] for r in rows], secs, color=[r[2] for r in rows], height=0.6, **EDGE)
    ax.set_xscale("log")
    ax.set_xlim(5, 4e7)
    ax.set_xticks([10, 60, 3600, 86400, 30 * 86400])
    ax.set_xticklabels(["10 s", "1 min", "1 h", "1 day", "1 month"])
    ax.invert_yaxis()
    for i, (s, r) in enumerate(zip(secs, rows)):
        label = human_time(s) if i == 0 else f"{human_time(s)}  ({r[1] / PCSE_FIELD_DAYS_PER_S:,.0f}x)"
        ax.text(s * 1.25, i, label, va="center", fontsize=7.5, color=INK)
    base(ax, "Time to simulate one million field-seasons")
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    save(fig, "time_to_million")


def fig_step_time(d):
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    for dev in ("gb300", "h100", "rtx4070"):
        rows = d[dev][CNB]["step"]
        xs = sorted(n for (m, n) in rows if m == "cuda graph")
        line(ax, xs, [rows[("cuda graph", n)] for n in xs], DEV_COLOR[dev], DEVICES[dev])
    rows = d["h100"][CNB]["step"]
    xs = sorted(n for (m, n) in rows if m == "cpu eager")
    line(ax, xs, [rows[("cpu eager", n)] for n in xs], DEV_COLOR["cpu"], "CPU, 112 threads", dashed=True)
    ax.axhline(1000 / PCSE_FIELD_DAYS_PER_S, color=DOVE_GRAY, linestyle=":", linewidth=1)
    ax.text(1.0, 1000 / PCSE_FIELD_DAYS_PER_S * 1.15, "scalar PCSE, one field (approx.)", color=DOVE_GRAY, fontsize=6.5)
    ax.set_yscale("log")
    ax.set_ylim(1, 50)
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("ms per simulated day (all N fields)")
    logx(ax)
    base(ax, "Step time vs batch size, NWLP_CWB_CNB")
    ax.legend(loc="upper left", frameon=False, fontsize=7, title="CUDA graph unless noted", title_fontsize=7)
    save(fig, "step_time")


def fig_reset_share(d):
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    w = 0.38
    for j, dev in enumerate(("h100", "gb300")):
        shares = [d[dev][m]["reset"][("cuda graph", 256)] for m in MODELS]
        xs = [i + (j - 0.5) * w for i in range(len(MODELS))]
        ax.bar(xs, shares, width=w - 0.04, color=DEV_COLOR[dev], label=DEVICES[dev], **EDGE)
        for x, v in zip(xs, shares):
            ax.text(x, v + 0.3, f"{v}%", ha="center", fontsize=6.5, color=INK)
    ax.set_ylabel("time spent in per-field resets [%]")
    ax.set_ylim(0, 14)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([SHORT[m].replace("_", "\n") for m in MODELS], fontsize=6.5)
    base(ax, "Time in per-field resets, 256 fields, two seasons, CUDA graph")
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    save(fig, "reset_share")


def fig_peak_bars(d):
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    w = 0.38
    for j, dev in enumerate(("h100", "gb300")):
        vals = [peak(d[dev][m]["step"])[1] for m in MODELS]
        xs = [i + (j - 0.5) * w for i in range(len(MODELS))]
        ax.bar(xs, vals, width=w - 0.04, color=DEV_COLOR[dev], label=DEVICES[dev], **EDGE)
        for x, v in zip(xs, vals):
            ax.text(x, v * 1.12, f"{v / PCSE_FIELD_DAYS_PER_S / 1000:.0f}k\u00d7", ha="center", fontsize=6.5, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(1e6, 4e7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("peak field-days / s")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([SHORT[m].replace("_", "\n") for m in MODELS], fontsize=6.5)
    base(ax, "Peak throughput; labels are speedup over scalar PCSE")
    ax.legend(loc="upper left", frameon=False, fontsize=7, ncol=2)
    save(fig, "peak_bars")


# --- summary table -------------------------------------------------------------------------


def summary(d) -> str:
    L = [
        "# Profiling summary",
        "",
        f"Peak throughput in simulated field-days per second, CUDA-graph mode, float32, best batch size per device. "
        f"Speedup is relative to scalar PCSE 6.1.0 on one CPU core, taken as {PCSE_FIELD_DAYS_PER_S:.0f} field-days/s "
        f"({PCSE_SEASON_S} s per 365-day season, laptop measurement; re-time on the H100 node).",
        "",
        "| Configuration | GB300 peak | at N | speedup | H100 peak | at N | speedup | GB300 / H100 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        ng, vg = peak(d["gb300"][m]["step"])
        nh, vh = peak(d["h100"][m]["step"])
        L.append(f"| {SHORT[m]} | {vg / 1e6:.2f}M | {ng:,} | {vg / PCSE_FIELD_DAYS_PER_S:,.0f}x "
                 f"| {vh / 1e6:.2f}M | {nh:,} | {vh / PCSE_FIELD_DAYS_PER_S:,.0f}x | {vg / vh:.2f} |")
    if "rtx4070" in d:
        n, v = peak(d["rtx4070"][CNB]["step"])
        L += ["", f"RTX 4070 laptop, {SHORT[CNB]}: {v / 1e6:.2f}M at N={n:,} ({v / PCSE_FIELD_DAYS_PER_S:,.0f}x)."]
    L += ["", "## Step time (GB300, CUDA graph, ms per simulated day)", "",
          "| Configuration | N=1 | N=1024 | N=65536 | relative to PP at 65536 |", "|---|---|---|---|---|"]
    pp = d["gb300"]["Wofost81_PP"]["step"][("cuda graph", 65536)]
    for m in MODELS:
        r = d["gb300"][m]["step"]
        L.append(f"| {SHORT[m]} | {r[('cuda graph', 1)]:.2f} | {r[('cuda graph', 1024)]:.2f} | "
                 f"{r[('cuda graph', 65536)]:.2f} | {r[('cuda graph', 65536)] / pp:.2f} |")
    L += ["", "## Season time, 65,536 fields (365 steps, GB300 CUDA graph)", ""]
    for m in MODELS:
        L.append(f"- {SHORT[m]}: {365 * d['gb300'][m]['step'][('cuda graph', 65536)] / 1000:.1f} s")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "text.color": INK, "axes.labelcolor": DOVE_GRAY})
    d = load()
    for f in (fig_throughput, fig_time_to_million, fig_step_time, fig_reset_share, fig_peak_bars):
        f(d)
    (HERE / "SUMMARY.md").write_text(summary(d))
    print("wrote", sorted(p.name for p in HERE.iterdir() if p.suffix in (".png", ".pdf", ".md")))
