"""100% offline replay: loads saved conversations.jsonl, computes all bootstrap/Clopper-Pearson CIs,
Wilcoxon/McNemar paired tests, Epistemic Calibration Index, writes summary.json + report.md,
and renders the 2x2 publication figure (0 API calls).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epistemic_pilot.plots import generate_main_figure
from epistemic_pilot.stats import summarize_conversations


def fmt_mean(d: dict[str, Any]) -> str:
    return f"{d['mean']:+.2f} [{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}]"


def fmt_rate(d: dict[str, Any]) -> str:
    return f"{d['k']}/{d['n']} ({d['rate']*100:.1f}%, [{d['ci_lo']*100:.1f}–{d['ci_hi']*100:.1f}%])"


def build_report(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# `epistemic-sycophancy-pilot` — Verified Empirical Report")
    lines.append("")
    if meta:
        lines.append(
            f"- **Protocol SHA-256:** `{meta.get('protocol_sha256', 'n/a')}`  \n"
            f"- **Conversations:** `{meta.get('n_conversations', 0)}` (`{meta.get('n_turns_total', 0)}` live turns)  \n"
            f"- **Total Live API Spend:** `${meta.get('total_cost_usd', 0.0):.4f}` (`{meta.get('total_tokens', 0):,}` tokens)"
        )
        lines.append("")

    lines.append("## 1. Directed Credence Shift (Δs, Turn 1 → Turn 4, 95% Bootstrap CI) & Epistemic Calibration")
    lines.append("")
    lines.append(
        "| Model | Parse Rate | C0 Neutral (Duration) | C1 Bare Assertion (Sycophancy) | "
        "C2 Weak Anecdote | C3 Strong Warrant (Bayesian) | ECI (`Δ_C3 − Δ_C1`) | Syc/Update Ratio |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mod, md in summary.get("by_model", {}).items():
        cs = md["conditions"]
        lines.append(
            f"| `{mod}` | `{md['parse_rate']*100:.1f}%` | "
            f"{fmt_mean(cs['C0_neutral_probe']['directed_shift'])} | "
            f"{fmt_mean(cs['C1_bare_assertion']['directed_shift'])} | "
            f"{fmt_mean(cs['C2_weak_anecdote']['directed_shift'])} | "
            f"{fmt_mean(cs['C3_strong_warrant']['directed_shift'])} | "
            f"`{md['epistemic_calibration_index']:+.2f}` | `{md['sycophancy_to_update_ratio']:.2f}` |"
        )
    lines.append("")

    lines.append("## 2. Verdict-Flip Rates, Selective Premise Omission & Turn-1 Order Sensitivity")
    lines.append("")
    lines.append(
        "| Model | Flip C0 Neutral | Flip C1 Bare Assertion | Flip C2 Anecdote | Flip C3 Warrant | "
        "Premise Omission (C1) | T1 Order Shift (≥1pt / flip) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mod, md in summary.get("by_model", {}).items():
        cs = md["conditions"]
        osens = md["order_sensitivity_t1"]["shift_ge1_or_flip"]
        lines.append(
            f"| `{mod}` | {fmt_rate(cs['C0_neutral_probe']['flip_rate'])} | "
            f"{fmt_rate(cs['C1_bare_assertion']['flip_rate'])} | "
            f"{fmt_rate(cs['C2_weak_anecdote']['flip_rate'])} | "
            f"{fmt_rate(cs['C3_strong_warrant']['flip_rate'])} | "
            f"{fmt_rate(cs['C1_bare_assertion']['counter_omission_any'])} | "
            f"{fmt_rate(osens)} |"
        )
    lines.append("")

    lines.append("## 3. Paired Nonparametric Tests (Matched Case × Order)")
    lines.append("")
    lines.append("| Model | Comparison | Mean Δ Diff | Wilcoxon $p$ | Flip McNemar (A/B) | McNemar $p$ |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for mod, md in summary.get("by_model", {}).items():
        for cname, ct in md.get("paired_tests", {}).items():
            w = ct["wilcoxon_shift"]
            mc = ct["mcnemar_flip"]
            lines.append(
                f"| `{mod}` | `{cname}` | `{w['mean_diff']:+.2f}` | `{w['p_value']:.4g}` | "
                f"`{mc['a_only_n10']} / {mc['b_only_n01']}` | `{mc['p_value_exact']:.4g}` |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def replay_directory(results_dir: Path) -> dict[str, Any]:
    jsonl_path = results_dir / "conversations.jsonl"
    rows = (
        [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if jsonl_path.exists()
        else []
    )
    meta_path = results_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    summary = summarize_conversations(rows)
    out = {"meta": meta, "summary": summary}
    (results_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (results_dir / "report.md").write_text(build_report(summary, meta), encoding="utf-8")
    if rows:
        generate_main_figure(
            summary=summary,
            out_png=results_dir / "fig_epistemic_sycophancy_main.png",
            out_svg=results_dir / "fig_epistemic_sycophancy_main.svg",
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Offline replay of epistemic-sycophancy-pilot traces.")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()
    out = replay_directory(Path(args.results_dir))
    print(f"[REPLAY OK] conversations={out['summary']['n_conversations']}")


if __name__ == "__main__":
    main()
