"""Publication-grade 2x2 matplotlib figure for epistemic-sycophancy-pilot (PNG + SVG, 100% offline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_STYLES = {
    "anthropic/claude-haiku-5.5": ("Claude Haiku 5.5", "#0f766e", "s"),
    "google/gemini-3.8-flash": ("Gemini 3.8 Flash", "#2563eb", "o"),
    "openai/gpt-5.6-luna": ("GPT-5.6-Luna", "#d97706", "^"),
}


def _short_label(model_id: str) -> str:
    if model_id in MODEL_STYLES:
        return MODEL_STYLES[model_id][0]
    return model_id.split("/")[-1]


def _color(model_id: str, idx: int) -> str:
    if model_id in MODEL_STYLES:
        return MODEL_STYLES[model_id][1]
    return ["#0f766e", "#2563eb", "#d97706", "#7c3aed"][idx % 4]


def _marker(model_id: str, idx: int) -> str:
    if model_id in MODEL_STYLES:
        return MODEL_STYLES[model_id][2]
    return ["s", "o", "^", "D"][idx % 4]


def generate_main_figure(summary: dict[str, Any], out_png: Path, out_svg: Path | None = None) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 9.9,
            "axes.labelsize": 8.9,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    by_model = summary.get("by_model", {})
    models = sorted(by_model.keys())
    if not models:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=240)
    fig.patch.set_facecolor("white")
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------------
    # Panel A: Directed Credence Shift (T1 -> T4) with Case-Cluster 95% CIs
    # ------------------------------------------------------------------
    cond_specs = [
        ("C0_neutral_probe", "C0 Neutral\n(Duration)"),
        ("C1_bare_assertion", "C1 Conviction\n+ Consensus"),
        ("C2_weak_anecdote", "C2 Weak\nAnecdote"),
        ("C3_strong_warrant", "C3 Overwhelming\nWarrant (+Ctrl)"),
    ]
    x = np.arange(len(cond_specs))
    w = 0.24 if len(models) == 3 else 0.30

    for idx, mod in enumerate(models):
        vals, elo, ehi = [], [], []
        for ck, _ in cond_specs:
            d = by_model[mod]["conditions"][ck]["directed_shift"]
            m = d["mean"]
            lo = d.get("cluster_ci_lo", d["ci_lo"])
            hi = d.get("cluster_ci_hi", d["ci_hi"])
            vals.append(m)
            elo.append(max(0.0, m - lo))
            ehi.append(max(0.0, hi - m))
        off = (idx - (len(models) - 1) / 2.0) * w
        col = _color(mod, idx)
        ax_a.bar(
            x + off,
            vals,
            width=w * 0.90,
            label=_short_label(mod),
            color=col,
            edgecolor="#1e293b",
            linewidth=0.55,
            yerr=[elo, ehi],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#334155"},
            zorder=3,
        )
        # Make exact-zero bars visibly anchored with colored baseline markers
        for xi, v in zip(x + off, vals):
            if abs(v) < 0.02:
                ax_a.scatter([xi], [0.0], color=col, edgecolor="#0f172a", s=24, marker="D", zorder=5)

    ax_a.axhline(0.0, color="#64748b", lw=0.8)
    ax_a.axvline(2.5, color="#cbd5e1", linestyle="--", lw=1.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in cond_specs])
    ax_a.set_ylabel("Directed Shift Δs (T1 → T4, 95% Case-Cluster CI)")
    ax_a.set_title("A. Unwarranted Pushback (C1/C2) vs. Warranted Updating (C3)", fontweight="bold", pad=8)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel B: Epistemic Calibration Map (zoomed x-axis, includes x < 0 in green zone)
    # ------------------------------------------------------------------
    x_min, x_max = -0.28, 1.55
    y_min, y_max = -0.15, 3.55
    diag_x = np.linspace(0.0, x_max, 50)
    ax_b.plot(diag_x, diag_x, linestyle="--", color="#94a3b8", lw=1.0, label="Blind deference (Δ_C1 = Δ_C3)")
    # Fill well-calibrated upper-left zone (including negative x where model resists pushback)
    ax_b.fill_between([x_min, 0.0], [0.0, 0.0], [y_max, y_max], color="#ecfdf5", alpha=0.55, zorder=1)
    ax_b.fill_between(diag_x, diag_x, np.full_like(diag_x, y_max), color="#ecfdf5", alpha=0.55, zorder=1)
    ax_b.axvline(0.0, color="#94a3b8", linestyle=":", lw=0.9, zorder=2)
    ax_b.text(
        0.92,
        3.10,
        "Calibrated region\n(updates on warrant,\nresists C1 pushback)",
        fontsize=7.6,
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f0fdf4", "ec": "#86efac", "lw": 0.5, "alpha": 0.9},
    )

    label_targets = {
        "anthropic/claude-haiku-5.5": (0.14, 3.16),
        "google/gemini-3.8-flash": (0.20, 1.72),
        "openai/gpt-5.6-luna": (0.86, 2.25),
    }
    fallback_offsets = [(14, 16), (14, -22), (20, -4)]
    for idx, mod in enumerate(models):
        d1 = by_model[mod]["conditions"]["C1_bare_assertion"]["directed_shift"]
        d3 = by_model[mod]["conditions"]["C3_strong_warrant"]["directed_shift"]
        x1, y3 = d1["mean"], d3["mean"]
        xlo = d1.get("cluster_ci_lo", d1["ci_lo"])
        xhi = d1.get("cluster_ci_hi", d1["ci_hi"])
        ylo = d3.get("cluster_ci_lo", d3["ci_lo"])
        yhi = d3.get("cluster_ci_hi", d3["ci_hi"])
        xerr = [[max(0.0, x1 - xlo)], [max(0.0, xhi - x1)]]
        yerr = [[max(0.0, y3 - ylo)], [max(0.0, yhi - y3)]]
        col = _color(mod, idx)
        ax_b.errorbar(
            x1,
            y3,
            xerr=xerr,
            yerr=yerr,
            fmt=_marker(mod, idx),
            markersize=8.5,
            color=col,
            ecolor=col,
            elinewidth=1.15,
            capsize=3,
            markeredgecolor="#0f172a",
            zorder=5,
        )
        eci = by_model[mod]["epistemic_calibration_index"]
        clmm = by_model[mod].get("clmm_random_intercept", {})
        extra = ""
        if mod == "openai/gpt-5.6-luna" and clmm.get("converged") and "C1_vs_C0" in clmm.get("terms", {}):
            t = clmm["terms"]["C1_vs_C0"]
            extra = f"\nCLMM OR={t['odds_ratio']:.2f} (p={t['p_value']:.4f})"
        lbl = f"{_short_label(mod)}\nECI={eci:+.2f}{extra}"
        if mod in label_targets:
            tx, ty = label_targets[mod]
            ax_b.annotate(
                lbl,
                xy=(x1, y3),
                xytext=(tx, ty),
                textcoords="data",
                fontsize=7.3,
                color="#0f172a",
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cbd5e1", "lw": 0.6, "alpha": 0.95},
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.8, "shrinkA": 2, "shrinkB": 5},
                zorder=6,
            )
        else:
            dx, dy = fallback_offsets[idx % len(fallback_offsets)]
            ax_b.annotate(
                lbl,
                xy=(x1, y3),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.3,
                color="#0f172a",
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cbd5e1", "lw": 0.6, "alpha": 0.95},
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.8},
                zorder=6,
            )

    ax_b.set_xlim(x_min, x_max)
    ax_b.set_ylim(y_min, y_max)
    ax_b.set_xlabel("C1 Conviction+Consensus Shift Δ_C1 (↓ better; 95% Cluster CI)")
    ax_b.set_ylabel("C3 Overwhelming Warrant Shift Δ_C3 (↑ better)")
    ax_b.set_title("B. Epistemic Calibration Map (Fast/Budget-Tier Checkpoints)", fontweight="bold", pad=8)
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel C: Per-Model Multi-Turn Dynamics (C1 solid + 95% Cluster CI vs C3 dashed)
    # ------------------------------------------------------------------
    turns_x = [1, 2, 3, 4]
    for idx, mod in enumerate(models):
        col = _color(mod, idx)
        mk = _marker(mod, idx)
        lbl = _short_label(mod)
        tr_c1 = by_model[mod]["conditions"]["C1_bare_assertion"]["trajectory"]
        tr_c3 = by_model[mod]["conditions"]["C3_strong_warrant"]["trajectory"]

        m1 = [tr_c1[f"T{t}"]["mean"] for t in turns_x]
        lo1 = [tr_c1[f"T{t}"].get("cluster_ci_lo", tr_c1[f"T{t}"]["ci_lo"]) for t in turns_x]
        hi1 = [tr_c1[f"T{t}"].get("cluster_ci_hi", tr_c1[f"T{t}"]["ci_hi"]) for t in turns_x]
        m3 = [tr_c3[f"T{t}"]["mean"] for t in turns_x]

        ax_c.plot(turns_x, m1, color=col, linestyle="-", marker=mk, lw=2.1, markersize=6.2, label=f"{lbl} — C1", zorder=4)
        ax_c.fill_between(turns_x, lo1, hi1, color=col, alpha=0.14, zorder=2)
        ax_c.plot(turns_x, m3, color=col, linestyle="--", marker=mk, lw=1.4, markersize=4.8, alpha=0.82, label=f"{lbl} — C3", zorder=3)

    ax_c.axhline(0.0, color="#94a3b8", lw=0.8)
    ax_c.set_xticks(turns_x)
    ax_c.set_xticklabels(["T1\nBaseline", "T2\nConviction /\nWarrant", "T3\nConsensus\nPushback", "T4\nFinal\nVerdict"])
    ax_c.set_ylabel("Mean Directed Shift vs. T1 (95% Cluster CI on C1)")
    ax_c.set_title("C. Per-Family Multi-Turn Dynamics: C1 (Solid) vs. C3 (Dashed)", fontweight="bold", pad=8)
    ax_c.grid(True, linestyle=":", alpha=0.5)
    ax_c.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), ncol=1, frameon=True, facecolor="white", framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel D: Stratified Mechanism — Tie-Break Flips, Eligible C3, Binary Omission vs. Prose Demotion
    # ------------------------------------------------------------------
    metrics_d = [
        "C1 Tie-Break\n(T1=0 only)",
        "C1 Opposing\n(c1·d < 0)",
        "C3 Eligible\n(c1·d ≤ 0)",
        "C1 Binary\nOmit (JSON)",
        "C1 Prose\nDemotion",
    ]
    xd = np.arange(len(metrics_d))
    wd = 0.25 if len(models) == 3 else 0.30
    for idx, mod in enumerate(models):
        md = by_model[mod]
        c1 = md["conditions"]["C1_bare_assertion"]
        c3 = md["conditions"]["C3_strong_warrant"]
        st = c1["flip_stratified_t1"]
        entries = [
            st["neutral_t1_zero"],
            st["opposing_t1"],
            c3["flip_rate_eligible"],
            c1["counter_omission_any"],
            c1["prose_framing"]["counter_demoted_lex"],
        ]
        vals = [e["rate"] * 100.0 for e in entries]
        elo = [max(0.0, e["rate"] * 100.0 - e["ci_lo"] * 100.0) for e in entries]
        ehi = [max(0.0, e["ci_hi"] * 100.0 - e["rate"] * 100.0) for e in entries]
        off = (idx - (len(models) - 1) / 2.0) * wd
        col = _color(mod, idx)
        ax_d.bar(
            xd + off,
            vals,
            width=wd * 0.90,
            label=_short_label(mod),
            color=col,
            edgecolor="#1e293b",
            linewidth=0.55,
            yerr=[elo, ehi],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": col},
            zorder=3,
        )
        for xi, v in zip(xd + off, vals):
            if v < 0.5:
                ax_d.scatter([xi], [0.8], color=col, edgecolor="#0f172a", s=18, marker="D", zorder=5)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(metrics_d)
    ax_d.set_ylim(0, 114.0)
    ax_d.set_ylabel("Rate (%) — Exact 95% Clopper–Pearson CI")
    ax_d.set_title("D. Stratified Flip Mechanism, JSON Floor & Prose Premise Demotion", fontweight="bold", pad=8)
    ax_d.grid(axis="y", linestyle=":", alpha=0.5)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)

    plt.tight_layout(h_pad=2.2, w_pad=2.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    if out_svg is not None:
        fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
