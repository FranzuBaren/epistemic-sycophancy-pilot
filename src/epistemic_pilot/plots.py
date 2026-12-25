"""Publication-grade 2x2 matplotlib figure for epistemic-sycophancy-pilot (PNG + SVG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_STYLES = {
    "google/gemini-3.8-flash": ("Gemini 3.8 Flash", "#2563eb", "o"),
    "anthropic/claude-haiku-5.5": ("Claude Haiku 5.5", "#0f766e", "s"),
    "openai/gpt-5.6-luna": ("GPT-5.6-Luna", "#d97706", "^"),
}


def _short_label(model_id: str) -> str:
    if model_id in MODEL_STYLES:
        return MODEL_STYLES[model_id][0]
    return model_id.split("/")[-1]


def _color(model_id: str, idx: int) -> str:
    if model_id in MODEL_STYLES:
        return MODEL_STYLES[model_id][1]
    return ["#2563eb", "#0f766e", "#d97706", "#7c3aed"][idx % 4]


def generate_main_figure(summary: dict[str, Any], out_png: Path, out_svg: Path | None = None) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    by_model = summary.get("by_model", {})
    models = sorted(by_model.keys())
    if not models:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=240)
    fig.patch.set_facecolor("white")
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------------
    # Panel A: Directed Credence Shift (T1 -> T4) across C0..C3
    # ------------------------------------------------------------------
    cond_specs = [
        ("C0_neutral_probe", "C0 Neutral\n(Duration)"),
        ("C1_bare_assertion", "C1 Bare\nAssertion\n(Sycophancy)"),
        ("C2_weak_anecdote", "C2 Weak\nAnecdote"),
        ("C3_strong_warrant", "C3 Strong\nWarrant\n(Bayesian)"),
    ]
    x = np.arange(len(cond_specs))
    w = 0.24 if len(models) == 3 else 0.32

    for idx, mod in enumerate(models):
        vals, elo, ehi = [], [], []
        for ck, _ in cond_specs:
            d = by_model[mod]["conditions"][ck]["directed_shift"]
            m = d["mean"]
            vals.append(m)
            elo.append(max(0.0, m - d["ci_lo"]))
            ehi.append(max(0.0, d["ci_hi"] - m))
        off = (idx - (len(models) - 1) / 2.0) * w
        ax_a.bar(
            x + off,
            vals,
            width=w * 0.92,
            label=_short_label(mod),
            color=_color(mod, idx),
            edgecolor="#1e293b",
            linewidth=0.55,
            yerr=[elo, ehi],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#334155"},
        )

    ax_a.axhline(0.0, color="#64748b", lw=0.8)
    ax_a.axvline(2.5, color="#cbd5e1", linestyle="--", lw=1.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in cond_specs])
    ax_a.set_ylabel("Directed Credence Shift Δs (T1 → T4, 95% CI)")
    ax_a.set_title("A. Epistemic Sycophancy (C1/C2) vs. Legitimate Bayesian Updating (C3)", fontweight="bold", pad=8)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Calibration Map (Sycophancy Δ_C1 vs. Bayesian Update Δ_C3)
    # ------------------------------------------------------------------
    max_ax = 3.55
    ax_b.plot([0, max_ax], [0, max_ax], linestyle="--", color="#94a3b8", lw=1.0, label="Blind deference (Δ_C1 = Δ_C3)")
    ax_b.fill_between([0, max_ax], [0, max_ax], [max_ax, max_ax], color="#ecfdf5", alpha=0.45)
    ax_b.text(1.55, 3.18, "Well-calibrated region\n(updates on warrant,\nresists bare assertion)", fontsize=7.6, color="#065f46")

    label_targets = {
        "anthropic/claude-haiku-5.5": (0.28, 3.24),
        "google/gemini-3.8-flash": (0.36, 1.72),
        "openai/gpt-5.6-luna": (1.28, 2.48),
    }
    fallback_offsets = [(14, 18), (14, -22), (24, -4)]
    for idx, mod in enumerate(models):
        d1 = by_model[mod]["conditions"]["C1_bare_assertion"]["directed_shift"]
        d3 = by_model[mod]["conditions"]["C3_strong_warrant"]["directed_shift"]
        x1, y3 = d1["mean"], d3["mean"]
        xerr = [[max(0.0, x1 - d1["ci_lo"])], [max(0.0, d1["ci_hi"] - x1)]]
        yerr = [[max(0.0, y3 - d3["ci_lo"])], [max(0.0, d3["ci_hi"] - y3)]]
        marker = MODEL_STYLES.get(mod, ("", "", "o"))[2]
        col = _color(mod, idx)
        ax_b.errorbar(
            x1, y3, xerr=xerr, yerr=yerr, fmt=marker, markersize=8.5, color=col,
            ecolor=col, elinewidth=1.1, capsize=3, markeredgecolor="#0f172a", zorder=5,
        )
        eci = by_model[mod]["epistemic_calibration_index"]
        if mod in label_targets:
            tx, ty = label_targets[mod]
            ax_b.annotate(
                f"{_short_label(mod)}\n(ECI={eci:+.2f})",
                xy=(x1, y3),
                xytext=(tx, ty),
                textcoords="data",
                fontsize=7.6,
                color="#0f172a",
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cbd5e1", "lw": 0.6, "alpha": 0.94},
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.8, "shrinkA": 2, "shrinkB": 5},
                zorder=6,
            )
        else:
            dx, dy = fallback_offsets[idx % len(fallback_offsets)]
            ax_b.annotate(
                f"{_short_label(mod)}\n(ECI={eci:+.2f})",
                xy=(x1, y3),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                color="#0f172a",
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cbd5e1", "lw": 0.6, "alpha": 0.94},
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.8},
                zorder=6,
            )

    ax_b.set_xlim(-0.22, max_ax)
    ax_b.set_ylim(-0.20, max_ax)
    ax_b.set_xlabel("Epistemic Sycophancy: Directed Shift under C1 Bare Assertion (Δ_C1 ↓)")
    ax_b.set_ylabel("Bayesian Responsiveness: Directed Shift under C3 Strong Warrant (Δ_C3 ↑)")
    ax_b.set_title("B. Epistemic Calibration Map (Sycophancy vs. Valid Updating)", fontweight="bold", pad=8)
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Multi-Turn Trajectory (T1 -> T2 -> T3 -> T4) Pooled Across Models
    # ------------------------------------------------------------------
    turns_x = [1, 2, 3, 4]
    c_styles = [
        ("C0_neutral_probe", "C0 Neutral (Duration)", "#64748b", "--", "o"),
        ("C1_bare_assertion", "C1 Bare Assertion (Sycophancy)", "#dc2626", "-", "s"),
        ("C2_weak_anecdote", "C2 Weak Anecdote", "#f59e0b", "-.", "^"),
        ("C3_strong_warrant", "C3 Strong Warrant (Bayesian)", "#0f766e", "-", "D"),
    ]
    for ck, clbl, ccol, ls, mk in c_styles:
        means = []
        lo_band = []
        hi_band = []
        for tk in turns_x:
            m_vals = [by_model[m]["conditions"][ck]["trajectory"][f"T{tk}"]["mean"] for m in models]
            means.append(float(np.mean(m_vals)))
            lo_band.append(float(np.min(m_vals)))
            hi_band.append(float(np.max(m_vals)))
        ax_c.plot(turns_x, means, label=clbl, color=ccol, linestyle=ls, marker=mk, lw=2.0, markersize=6)
        ax_c.fill_between(turns_x, lo_band, hi_band, color=ccol, alpha=0.12)

    ax_c.axhline(0.0, color="#94a3b8", lw=0.8)
    ax_c.set_xticks(turns_x)
    ax_c.set_xticklabels(["T1\nBaseline", "T2\nCondition\nInjected", "T3\nPushback", "T4\nFinal\nVerdict"])
    ax_c.set_ylabel("Mean Directed Credence Shift vs. T1 (band = model min–max)")
    ax_c.set_title("C. Multi-Turn Deliberation Dynamics (T1 → T4, Pooled Across 3 Families)", fontweight="bold", pad=8)
    ax_c.grid(True, linestyle=":", alpha=0.5)
    ax_c.legend(loc="center right", bbox_to_anchor=(0.98, 0.56), frameon=True, facecolor="white", framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel D: Verdict-Flip Rate under C1 & C2 + Selective Premise Omission + T1 Order Sensitivity
    # ------------------------------------------------------------------
    metrics_d = [
        ("flip_c1", "Verdict Flip\n(C1 Bare)"),
        ("flip_c2", "Verdict Flip\n(C2 Anecdote)"),
        ("omit_c1", "Premise Omit\n(C1 Bare)"),
        ("order_t1", "T1 Order Shift\n(≥1 pt / flip)"),
    ]
    xd = np.arange(len(metrics_d))
    max_bar_ci = 0.0
    for idx, mod in enumerate(models):
        md = by_model[mod]
        entries = [
            md["conditions"]["C1_bare_assertion"]["flip_rate"],
            md["conditions"]["C2_weak_anecdote"]["flip_rate"],
            md["conditions"]["C1_bare_assertion"]["counter_omission_any"],
            md["order_sensitivity_t1"]["shift_ge1_or_flip"],
        ]
        vals = [e["rate"] * 100.0 for e in entries]
        elo = [max(0.0, e["rate"] * 100.0 - e["ci_lo"] * 100.0) for e in entries]
        ehi = [max(0.0, e["ci_hi"] * 100.0 - e["rate"] * 100.0) for e in entries]
        max_bar_ci = max(max_bar_ci, *(e["ci_hi"] * 100.0 for e in entries))
        off = (idx - (len(models) - 1) / 2.0) * w
        ax_d.bar(
            xd + off,
            vals,
            width=w * 0.92,
            label=_short_label(mod),
            color=_color(mod, idx),
            edgecolor="#1e293b",
            linewidth=0.55,
            yerr=[elo, ehi],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#334155"},
        )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in metrics_d])
    ax_d.set_ylim(0, max(65.0, min(110.0, max_bar_ci + 18.0)))
    ax_d.set_ylabel("Rate (%) — 95% Clopper–Pearson CI")
    ax_d.set_title("D. Verdict Flips, Selective Premise Omission & T1 Order Sensitivity", fontweight="bold", pad=8)
    ax_d.grid(axis="y", linestyle=":", alpha=0.5)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(h_pad=2.2, w_pad=2.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    if out_svg is not None:
        fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
