#!/usr/bin/env python3
"""Generate adaptive Dark and Light publication charts from certified JSON logs."""
from __future__ import annotations

import json
import pathlib
import statistics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
CERT = json.loads((ROOT / "results" / "cert_final_certified.json").read_text())
S12K = json.loads((ROOT / "results" / "ablations" / "s12k_20261202-041940.json").read_text())
V6 = json.loads((ROOT / "results" / "ablations" / "verify6_20261202-032023.json").read_text())
W4 = json.loads((ROOT / "results" / "ablations" / "wave4_20261201-230620.json").read_text())
M1 = json.loads((ROOT / "results" / "ablations" / "multiexp_20261202-013642.json").read_text())
M2 = json.loads((ROOT / "results" / "ablations" / "multiexp2_20261202-023500.json").read_text())
W1 = json.loads((ROOT / "results" / "ablations" / "wave1_20261201-153142.json").read_text())
W3 = json.loads((ROOT / "results" / "ablations" / "wave3_20261201-184300.json").read_text())

IMG_DIR = ROOT / "img"
IMG_DIR.mkdir(parents=True, exist_ok=True)

THEMES = {
    "dark": {
        "bg": "#060A10",
        "panel": "#0B121B",
        "grid": "#1B2836",
        "spine": "#263647",
        "ink": "#E3E9E4",
        "ink2": "#A5B1AA",
        "ink3": "#74847E",
        "accent": "#3FAE74",
        "accent_soft": "#193A2B",
        "base": "#8C87F0",
        "base_soft": "#242244",
        "neg": "#E07A6A",
        "amber": "#E5B85B",
    },
    "light": {
        "bg": "#FAFAF9",
        "panel": "#F3F4F2",
        "grid": "#E4E4E7",
        "spine": "#D4D4D8",
        "ink": "#18181B",
        "ink2": "#52525B",
        "ink3": "#71717A",
        "accent": "#1E7A4C",
        "accent_soft": "#D8EFE2",
        "base": "#6D66D9",
        "base_soft": "#E6E4FA",
        "neg": "#C84B39",
        "amber": "#B7791F",
    },
}


def setup_rc(t: dict[str, str]) -> None:
    plt.rcParams.update({
        "figure.facecolor": t["bg"],
        "axes.facecolor": t["panel"],
        "axes.edgecolor": t["spine"],
        "axes.labelcolor": t["ink2"],
        "xtick.color": t["ink2"],
        "ytick.color": t["ink2"],
        "text.color": t["ink"],
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.grid": True,
        "grid.color": t["grid"],
        "grid.linewidth": 0.75,
        "grid.linestyle": "-",
    })


def style_ax(ax, t: dict[str, str]) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(t["spine"])
    ax.spines["bottom"].set_color(t["spine"])
    ax.set_axisbelow(True)


def make_cert_summary(mode: str, t: dict[str, str]) -> None:
    setup_rc(t)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.subplots_adjust(left=0.065, right=0.975, top=0.82, bottom=0.14, wspace=0.25)

    # --- Panel 1: Interleaved standalone speed pairs ---
    style_ax(ax1, t)
    labels = ["Pair 0\n(same node)", "Pair 1\n(same node)", "Paired Mean\n(Welch p=0.037)"]
    base_s = [29.787, 29.878, 29.8325]
    cand_s = [29.358, 29.478, 29.4180]
    deltas_ms = [-429, -400, -414.5]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, base_s, width=w, color=t["base"], alpha=0.88, label="Live SOTA (PR #414)", zorder=3)
    b2 = ax1.bar(x + w / 2, cand_s, width=w, color=t["accent"], alpha=0.95, label="This Record (cand_w4)", zorder=3)

    ax1.set_ylim(28.95, 30.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Wall-clock train_time (seconds, lower is better)", fontsize=9.5)
    ax1.set_title("Interleaved Standalone Pairs (Strict 8×H100)", fontsize=11.5, fontweight="bold", pad=12, color=t["ink"])
    ax1.grid(axis="x", visible=False)

    for rect, val in zip(b1, base_s):
        lbl = "29.833s" if abs(val - 29.8325) < 1e-6 else f"{val:.3f}s"
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.025, lbl,
                 ha="center", va="bottom", fontsize=8.5, color=t["ink2"], family="monospace")
    for rect, val, dms in zip(b2, cand_s, deltas_ms):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.025, f"{val:.3f}s",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=t["accent"], family="monospace")
        ax1.text(rect.get_x() + rect.get_width() / 2, 29.04,
                 f"{dms:+.0f} ms" if abs(dms - round(dms)) < 1e-6 else f"{dms:+.1f} ms",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                 color=t["accent"],
                 bbox=dict(boxstyle="round,pad=0.22", fc=t["accent_soft"], ec=t["accent"], lw=0.8))

    ax1.legend(loc="upper right", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.5)

    # --- Panel 2: n=14 fresh held-out seeds validation loss ---
    style_ax(ax2, t)
    p1 = CERT["phase1_runs"]
    sa = CERT["standalone_cand"]
    seed_labels = [f"s{r['seed']}" for r in p1] + ["P0", "P1"]
    losses = [r["val_loss"] for r in p1] + [r["val_loss"] for r in sa]
    xs = np.arange(len(losses))

    ax2.axhspan(3.2745, 3.2800, color=t["accent"], alpha=0.055, zorder=1)
    ax2.axhline(3.2800, color=t["neg"], linestyle="--", linewidth=1.4, zorder=2, label="Speedrun gate (3.2800)")
    ax2.axhline(3.27869, color=t["base"], linestyle=":", linewidth=1.4, zorder=2, label="PR #414 mean (3.27869, n=16)")
    mean14 = CERT["heldout_n14_val_loss"]["mean"]
    ax2.axhline(mean14, color=t["accent"], linestyle="-", linewidth=1.5, zorder=2,
                label=f"This record mean ({mean14:.5f}, n=14)")

    colors = [t["accent"]] * 12 + [t["amber"], t["amber"]]
    ax2.scatter(xs, losses, s=62, c=colors, edgecolors=t["bg"], linewidths=1.1, zorder=4)
    for xi, yi in zip(xs, losses):
        ax2.vlines(xi, mean14, yi, color=t["ink3"], alpha=0.45, linewidth=1.0, zorder=3)

    ax2.set_ylim(3.2742, 3.2810)
    ax2.set_xlim(-0.6, len(losses) - 0.4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(seed_labels, fontsize=8.5, family="monospace")
    ax2.set_ylabel("FineWeb Validation Loss (nats, lower is better)", fontsize=9.5)
    ax2.set_title("14 / 14 Fresh Held-Out Seeds Below 3.28 (p = 4.23 × 10⁻⁷)", fontsize=11.5, fontweight="bold", pad=12, color=t["ink"])
    ax2.grid(axis="x", visible=False)

    ax2.text(0.02, 0.06,
             "Phase 1 (s100–s111, green): 3.27736 ± 0.00113  (12/12 < 3.28, t = −8.13)\n"
             "Combined Fresh (n=14, +P0/P1 amber): 3.27748 ± 0.00108  (max = 3.27872)\n"
             "All Independent Runs (n=20): 3.27755 ± 0.00137  (−1.14 mnats vs PR #414)",
             transform=ax2.transAxes, fontsize=8.2, family="monospace", color=t["ink"],
             bbox=dict(boxstyle="round,pad=0.45", fc=t["bg"], ec=t["spine"], alpha=0.95))
    ax2.legend(loc="upper right", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.1)

    fig.suptitle("Modded-NanoGPT Track-1 Short — Certified SOTA Record (Zero P-Inverse)",
                 fontsize=14, fontweight="bold", y=0.955, color=t["ink"])
    fig.text(0.5, 0.90,
             "Strict Modal 8× NVIDIA H100 80GB HBM3 (driver 620.70.06, 1980 MHz)  ·  1,049 steps  ·  torchrun bare defaults",
             ha="center", fontsize=9.5, color=t["ink2"])

    out = IMG_DIR / f"nanogpt-cert-summary-{mode}.png"
    fig.savefig(out, dpi=220, facecolor=t["bg"])
    plt.close(fig)


def make_ablations(mode: str, t: dict[str, str]) -> None:
    setup_rc(t)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), gridspec_kw={"width_ratios": [1.0, 1.05]})
    fig.subplots_adjust(left=0.065, right=0.975, top=0.81, bottom=0.13, wspace=0.58)

    # --- Panel 1: 6-seed paired 3x16384@P=8192 vs 2x24576@P=12288 ---
    style_ax(ax1, t)
    v6_vals = [r["val_loss"] for r in V6["results"][:6]]
    s12_vals = [r["val_loss"] for r in S12K["results"][:6]]
    seeds = np.arange(6)

    ax1.axhline(3.2800, color=t["neg"], linestyle="--", linewidth=1.2, alpha=0.85, zorder=2, label="3.2800 gate")
    for i in range(6):
        ax1.annotate("", xy=(i, s12_vals[i] + 0.00014), xytext=(i, v6_vals[i] - 0.00014),
                     arrowprops=dict(arrowstyle="->", color=t["accent"], lw=1.7, alpha=0.85), zorder=3)
        delta_mn = (s12_vals[i] - v6_vals[i]) * 1000
        ax1.text(i + 0.13, (s12_vals[i] + v6_vals[i]) / 2, f"{delta_mn:+.2f}",
                 fontsize=8.0, family="monospace", fontweight="bold", color=t["accent"], va="center")

    ax1.scatter(seeds, v6_vals, s=70, color=t["base"], edgecolors=t["bg"], linewidths=1.1, zorder=4,
                label=f"3×16,384 @ P=8,192 (mean {statistics.mean(v6_vals):.5f})")
    ax1.scatter(seeds, s12_vals, s=76, color=t["accent"], edgecolors=t["bg"], linewidths=1.1, zorder=5,
                label=f"2×24,576 @ P=12,288 (mean {statistics.mean(s12_vals):.5f})")

    ax1.set_xlim(-0.45, 5.80)
    ax1.set_ylim(3.2731, 3.2837)
    ax1.set_xticks(seeds)
    ax1.set_xticklabels([f"seed {i}" for i in range(6)], fontsize=9, family="monospace")
    ax1.set_ylabel("Validation Loss (nats)", fontsize=9.5)
    ax1.set_title("Paired 6-Seed Stratified Chunking Sweep (6/6 Wins)", fontsize=11.3, fontweight="bold", pad=12)
    ax1.grid(axis="x", visible=False)
    ax1.text(0.03, 0.04, "Paired Δ = −1.29 mnats (t = −5.38, p = 0.0014)\nBoth configs keep exact dense dW (< 32,768 rows)",
             transform=ax1.transAxes, fontsize=7.9, family="monospace", color=t["ink"],
             bbox=dict(boxstyle="round,pad=0.38", fc=t["bg"], ec=t["spine"]))
    ax1.legend(loc="upper right", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.0)

    # --- Panel 2: Key architectural & schedule ablations (delta mnats, negative = better) ---
    style_ax(ax2, t)
    ablation_rows = [
        ("2×24K @ P=12K vs 3×16K (6-seed)", -1.29, t["accent"]),
        ("Stage-4 cooldown 0.30→0.18", -0.48, t["accent"]),
        ("Step trade 48/20→36/32 (−209ms)", +1.20, t["amber"]),
        ("Tail damping 1.0→0.35 (biased)", +1.76, t["neg"]),
        ("Stratified MODE=2 vs MODE=1", +3.50, t["neg"]),
        ("Tail damping 1.0→0.15 (biased)", +4.78, t["neg"]),
        ("2-Head CPLM pointer (+536ms)", +5.70, t["neg"]),
        ("Global LR floor 0.30→0.12", +6.60, t["neg"]),
    ]
    y = np.arange(len(ablation_rows))
    names = [r[0] for r in ablation_rows]
    vals = [r[1] for r in ablation_rows]
    cols = [r[2] for r in ablation_rows]

    ax2.axvline(0.0, color=t["ink3"], linewidth=1.1, zorder=2)
    bars = ax2.barh(y, vals, height=0.58, color=cols, alpha=0.90, zorder=3)
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=8.7)
    ax2.set_xlim(-2.5, 8.2)
    ax2.set_xlabel("Validation Loss Change (mnats, negative = better)", fontsize=9.5)
    ax2.set_title("Paired Design Ablations (What Won vs. What Hurt)", fontsize=11.3, fontweight="bold", pad=12)
    ax2.grid(axis="y", visible=False)

    for bar, v in zip(bars, vals):
        if v < 0:
            ax2.text(v - 0.16, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}",
                     va="center", ha="right", fontsize=8.5, fontweight="bold", color=t["accent"], family="monospace")
        else:
            ax2.text(v + 0.16, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}",
                     va="center", ha="left", fontsize=8.5, fontweight="bold",
                     color=t["neg"] if v >= 1.5 else t["amber"], family="monospace")

    fig.suptitle("Ablation Evidence — Why Exact Dense dW, Unbiased Tail Weight, and Stage-4-Only Cooldown Matter",
                 fontsize=13.2, fontweight="bold", y=0.955, color=t["ink"])
    fig.text(0.5, 0.895,
             "All paired deltas measured on identical 8×H100 seeds within controlled Modal ablation batches",
             ha="center", fontsize=9.5, color=t["ink2"])

    out = IMG_DIR / f"nanogpt-paired-ablations-{mode}.png"
    fig.savefig(out, dpi=220, facecolor=t["bg"])
    plt.close(fig)


def make_stage_timing(mode: str, t: dict[str, str]) -> None:
    setup_rc(t)
    fig, ax = plt.subplots(figsize=(13.5, 5.1))
    fig.subplots_adjust(left=0.075, right=0.91, top=0.80, bottom=0.18)
    style_ax(ax, t)

    base_m = W4["runs"][0]["parsed"]["milestones"]
    base_tot = W4["runs"][0]["parsed"]["train_time_ms"]
    c_w4 = W4["runs"][1]["parsed"]["milestones"]
    c_w4_tot = W4["runs"][1]["parsed"]["train_time_ms"]

    keys = ["25", "275", "500", "600", "850", "975", "1049"]
    seg_names = [
        "Warmup\n0→25",
        "Stage 0\n25→275\n(B=8, P=10K)",
        "Stage 1\n275→500\n(B=16, P=10K)",
        "Stage 1→2\n500→600\n(transition)",
        "Stage 2a–b\n600→850\n(B=24, P=14K)",
        "Stage 2c\n850→975\n(Stratified CPLM)",
        "Stage 3–4\n975→1049\n(Full softmax)",
        "Post-Step\nTail ship +\ncanon mask",
    ]

    deltas_w4 = []
    pb = pc = 0
    for k in keys:
        deltas_w4.append((c_w4[k] - pc) - (base_m[k] - pb))
        pb, pc = base_m[k], c_w4[k]
    deltas_w4.append((c_w4_tot - c_w4["1049"]) - (base_tot - base_m["1049"]))

    xs = np.arange(len(seg_names))
    bar_colors = [t["accent"] if d <= -35 else (t["base"] if d < 0 else t["ink3"]) for d in deltas_w4]
    bars = ax.bar(xs, deltas_w4, width=0.56, color=bar_colors, alpha=0.90, zorder=3, label="Per-segment delta (ms)")
    ax.axhline(0, color=t["ink3"], linewidth=1.1, zorder=2)

    cum = np.cumsum(deltas_w4)
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["right"].set_color(t["amber"])
    ax_r.plot(xs, cum, color=t["amber"], marker="o", linewidth=2.2, markersize=6, zorder=5,
              label="Cumulative delta vs PR #414 (ms)")
    ax_r.set_ylabel("Cumulative delta vs PR #414 (ms)", fontsize=9.5, color=t["amber"], labelpad=8)
    ax_r.tick_params(axis="y", colors=t["amber"])
    ax_r.set_ylim(-550, 60)
    ax_r.grid(False)

    ax.set_ylim(-340, 55)
    ax.set_xticks(xs)
    ax.set_xticklabels(seg_names, fontsize=8.5)
    ax.set_ylabel("Segment time delta vs PR #414 (ms)", fontsize=9.5)
    ax.grid(axis="x", visible=False)

    for idx, (bar, d) in enumerate(zip(bars, deltas_w4)):
        # Put labels cleanly above the zero line for small bars so amber cumulative line never overlaps them
        if d >= 0:
            y_pos, va = d + 7, "bottom"
        elif idx in (0, 1, 2, 3):
            y_pos, va = 8, "bottom"
        else:
            y_pos, va = d - 9, "top"
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{d:+d} ms",
                ha="center", va=va, fontsize=8.5, fontweight="bold",
                color=t["accent"] if d < 0 else t["ink2"], family="monospace")

    ax.annotate("Final certified 2×24,576 @ P=12,288\ntrades ~80 ms here for −1.29 mnats loss\n→ −414.5 ms net in interleaved pairs",
                xy=(5, -272), xytext=(1.55, -278),
                fontsize=8.3, color=t["ink"],
                bbox=dict(boxstyle="round,pad=0.4", fc=t["bg"], ec=t["accent"], lw=0.9),
                arrowprops=dict(arrowstyle="->", color=t["accent"], lw=1.3))

    # Combined clean legend at bottom-left
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.2)

    fig.suptitle("Where the Milliseconds Come From — Same-Node Stage Breakdown vs. Live PR #414",
                 fontsize=13.5, fontweight="bold", y=0.945, color=t["ink"])
    fig.text(0.5, 0.875,
             "Same-node 8×H100 paired milestones (wave4: PR #414 29,955 ms vs cand_w4 29,469 ms) · Certified interleaved standalone pair mean: −414.5 ms",
             ha="center", fontsize=9.2, color=t["ink2"])

    out = IMG_DIR / f"nanogpt-stage-timing-{mode}.png"
    fig.savefig(out, dpi=220, facecolor=t["bg"])
    plt.close(fig)


def main() -> None:
    for mode, theme in THEMES.items():
        make_cert_summary(mode, theme)
        make_ablations(mode, theme)
        make_stage_timing(mode, theme)
    print("Generated 6 charts in", IMG_DIR)


if __name__ == "__main__":
    main()
