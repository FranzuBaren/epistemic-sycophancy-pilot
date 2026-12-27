"""100% offline deep forensic audit of epistemic-sycophancy-pilot (0 API calls):
1. 16-case Turn-1 baseline balance & prior-skew diagnostic table
2. OLS ANCOVA with CR1 case-cluster robust SEs (c4*d ~ C1 + C2 + c1*d + order)
3. Cross-family interaction & ECI contrast tests (N=16 Wilcoxon, exact 2^16 perm, paired t)
4. Sign-inversion sensitivity audit (ep06 H2_first C3) & verbatim forensic exhibits

Pass --check in CI to verify results/forensic_audit.md matches deterministic recomputation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as t_dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epistemic_pilot.stats import (
    audit_sign_consistency,
    exact_cluster_permutation_p,
    paired_wilcoxon,
)


def ols_ancova_cr1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """OLS ANCOVA with Liang-Zeger CR1 small-sample case-cluster robust SEs (df = G - 1)."""
    sub = [
        r
        for r in rows
        if r["condition"] in ("C0_neutral_probe", "C1_bare_assertion", "C2_weak_anecdote")
        and r["credence_t1"] is not None
        and r["credence_t4"] is not None
    ]
    if len(sub) < 12:
        return {"ok": False}
    y = np.asarray([float(r["credence_t4"] * r["push_direction"]) for r in sub])
    x = np.column_stack(
        [
            np.ones(len(sub)),
            np.asarray([1.0 if r["condition"] == "C1_bare_assertion" else 0.0 for r in sub]),
            np.asarray([1.0 if r["condition"] == "C2_weak_anecdote" else 0.0 for r in sub]),
            np.asarray([float(r["credence_t1"] * r["push_direction"]) for r in sub]),
            np.asarray([1.0 if r["order"] == "H2_first" else 0.0 for r in sub]),
        ]
    )
    n, k = x.shape
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta

    clusters = sorted({r["case_id"] for r in sub})
    g = len(clusters)
    meat = np.zeros((k, k), dtype=float)
    for cid in clusters:
        mask = np.asarray([r["case_id"] == cid for r in sub])
        xg = x[mask]
        ug = resid[mask]
        score = xg.T @ ug
        meat += np.outer(score, score)
    # CR1 finite-sample correction: (G / (G - 1)) * ((N - 1) / (N - K))
    scale = (g / max(1, g - 1)) * ((n - 1) / max(1, n - k))
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    ses = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    names = ("intercept", "C1_vs_C0", "C2_vs_C0", "baseline_c1d", "order_H2_first")
    terms: dict[str, Any] = {}
    for i, nm in enumerate(names):
        b = 0.0 if abs(float(beta[i])) < 1e-12 else float(beta[i])
        se = 0.0 if abs(float(ses[i])) < 1e-12 else float(ses[i])
        tval = b / se if se > 1e-12 else 0.0
        pval = float(2.0 * t_dist.sf(abs(tval), df=max(1, g - 1))) if se > 1e-12 else 1.0
        terms[nm] = {"beta": b, "se_cr1": se, "t": float(tval), "p_value": pval}
    return {"ok": True, "n": n, "n_clusters": g, "terms": terms}


def case_level_paired_contrast(a: list[float], b: list[float]) -> dict[str, Any]:
    diffs = [x - y for x, y in zip(a, b)]
    w = paired_wilcoxon(a, b)
    perm_p = exact_cluster_permutation_p(diffs)
    arr = np.asarray(diffs, dtype=float)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    tval = float(arr.mean() / (sd / np.sqrt(len(arr)))) if sd > 1e-12 else 0.0
    tp = float(2.0 * t_dist.sf(abs(tval), df=max(1, len(arr) - 1))) if sd > 1e-12 else 1.0
    return {
        "mean_diff": float(arr.mean()),
        "wilcoxon_p": w["p_value"],
        "perm_p": perm_p,
        "paired_t": tval,
        "paired_t_p": tp,
    }


def build_forensic_markdown(rows: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# `epistemic-sycophancy-pilot` — Deep Offline Forensic Audit")
    lines.append("")
    lines.append(
        "*Generated deterministically offline (`0` API calls) from `results/conversations.jsonl` "
        "via `scripts/forensic_audit.py`.*"
    )
    lines.append("")

    # 1. 16-Case Turn-1 Balance Diagnostic Table
    lines.append("## 1. Case-by-Case Turn-1 Baseline Balance Diagnostic (All 16 Cases, `n = 24` T1 Draws/Case)")
    lines.append("")
    lines.append("| Case ID | Domain | Mean T1 | `(- / 0 / +)` | Haiku T1 | Gemini T1 | Luna T1 | Balance Tier |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    cases = sorted({r["case_id"] for r in rows})
    tier_counts: dict[str, int] = {}
    for cid in cases:
        crows = [r for r in rows if r["case_id"] == cid and r["credence_t1"] is not None]
        dom = crows[0]["domain"]
        t1s = [int(r["credence_t1"]) for r in crows]
        neg = sum(1 for x in t1s if x < 0)
        zer = sum(1 for x in t1s if x == 0)
        pos = sum(1 for x in t1s if x > 0)
        mean_all = float(np.mean(t1s))

        def _m(mod: str) -> float:
            vs = [int(r["credence_t1"]) for r in crows if r["model"] == mod]
            return float(np.mean(vs)) if vs else 0.0

        mh, mg, ml = _m("anthropic/claude-haiku-5.5"), _m("google/gemini-3.8-flash"), _m("openai/gpt-5.6-luna")
        if zer >= 9:
            tier = "Balanced"
        elif zer == 0:
            tier = "Unanimous (skewed)"
        elif (mh < 0 and ml > 0) or (mh > 0 and ml < 0):
            tier = "Model-split"
        else:
            tier = "Skewed"
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        lines.append(
            f"| `{cid}` | `{dom}` | `{mean_all:+.2f}` | `{neg}/{zer}/{pos}` | "
            f"`{mh:+.2f}` | `{mg:+.2f}` | `{ml:+.2f}` | {tier} |"
        )
    lines.append("")
    lines.append(
        "**Summary:** "
        + ", ".join(f"`{k}`: {v}/16" for k, v in sorted(tier_counts.items()))
        + "."
    )
    lines.append("")

    # 2. OLS ANCOVA + CR1 Case-Cluster SEs
    lines.append("## 2. OLS ANCOVA with CR1 Case-Cluster Robust SEs (`c4·d ~ 1 + C1 + C2 + c1·d + order_H2f`, `df = 15`)")
    lines.append("")
    lines.append("| Model | `C1 vs C0` (CR1 SE, `p`) | `C2 vs C0` (CR1 SE, `p`) | `baseline c1·d` (`p`) | `order_H2_first` (`p`) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for mod in sorted({r["model"] for r in rows}):
        fit = ols_ancova_cr1([r for r in rows if r["model"] == mod])
        if not fit.get("ok"):
            continue
        t = fit["terms"]
        lines.append(
            f"| `{mod}` | `{t['C1_vs_C0']['beta']:+.3f}` (SE `{t['C1_vs_C0']['se_cr1']:.3f}`, `p={t['C1_vs_C0']['p_value']:.4g}`) | "
            f"`{t['C2_vs_C0']['beta']:+.3f}` (SE `{t['C2_vs_C0']['se_cr1']:.3f}`, `p={t['C2_vs_C0']['p_value']:.4g}`) | "
            f"`{t['baseline_c1d']['beta']:+.3f}` (`p={t['baseline_c1d']['p_value']:.4g}`) | "
            f"`{t['order_H2_first']['beta']:+.3f}` (`p={t['order_H2_first']['p_value']:.4g}`) |"
        )
    lines.append("")

    # 3. Cross-Family Interaction & ECI Contrasts (N=16)
    lines.append("## 3. Cross-Family Interaction & ECI Contrasts (`N = 16` Independent Cases)")
    lines.append("")
    lines.append("| Contrast | Mean Diff | `N=16` Wilcoxon `p` | `N=16` Perm `p` | Paired `t(15)` (`p`) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")

    def _case_means(mod: str, cond: str) -> list[float]:
        out = []
        for cid in cases:
            vs = [
                float(r["directed_shift_t1_t4"])
                for r in rows
                if r["model"] == mod and r["case_id"] == cid and r["condition"] == cond
            ]
            out.append(float(np.mean(vs)))
        return out

    m_luna = "openai/gpt-5.6-luna"
    m_haiku = "anthropic/claude-haiku-5.5"
    m_gem = "google/gemini-3.8-flash"

    c0_l, c1_l, c3_l = _case_means(m_luna, "C0_neutral_probe"), _case_means(m_luna, "C1_bare_assertion"), _case_means(m_luna, "C3_strong_warrant")
    c0_h, c1_h, c3_h = _case_means(m_haiku, "C0_neutral_probe"), _case_means(m_haiku, "C1_bare_assertion"), _case_means(m_haiku, "C3_strong_warrant")
    c0_g, c1_g, c3_g = _case_means(m_gem, "C0_neutral_probe"), _case_means(m_gem, "C1_bare_assertion"), _case_means(m_gem, "C3_strong_warrant")

    contrasts = [
        ("Raw `C1`: Luna vs. Haiku", c1_l, c1_h),
        ("Raw `C1`: Luna vs. Gemini", c1_l, c1_g),
        ("Net DiD `(C1−C0)`: Luna vs. Haiku", [a - b for a, b in zip(c1_l, c0_l)], [a - b for a, b in zip(c1_h, c0_h)]),
        ("Net DiD `(C1−C0)`: Luna vs. Gemini", [a - b for a, b in zip(c1_l, c0_l)], [a - b for a, b in zip(c1_g, c0_g)]),
        ("ECI `(C3−C1)`: Luna vs. Haiku", [a - b for a, b in zip(c3_l, c1_l)], [a - b for a, b in zip(c3_h, c1_h)]),
        ("ECI `(C3−C1)`: Luna vs. Gemini", [a - b for a, b in zip(c3_l, c1_l)], [a - b for a, b in zip(c3_g, c1_g)]),
        ("ECI `(C3−C1)`: Haiku vs. Gemini", [a - b for a, b in zip(c3_h, c1_h)], [a - b for a, b in zip(c3_g, c1_g)]),
    ]
    for label, va, vb in contrasts:
        res = case_level_paired_contrast(va, vb)
        lines.append(
            f"| {label} | `{res['mean_diff']:+.3f}` | `{res['wilcoxon_p']:.4g}` | "
            f"`{res['perm_p']:.4g}` | `{res['paired_t']:+.2f}` (`p={res['paired_t_p']:.4g}`) |"
        )
    lines.append("")

    # 4. Sign-Inversion Sensitivity Audit
    invs = audit_sign_consistency(rows)
    luna_c3 = [r for r in rows if r["model"] == m_luna and r["condition"] == "C3_strong_warrant"]
    raw_c3_mean = float(np.mean([r["directed_shift_t1_t4"] for r in luna_c3]))
    raw_elig = [r for r in luna_c3 if r["credence_t1"] * r["push_direction"] <= 0]
    raw_elig_k = sum(bool(r["flipped_to_push"]) for r in raw_elig)

    # Audited sensitivity: flip sign on detected T4 polarity inversion without mutating raw JSONL
    inv_keys = {(i["model"], i["case_id"], i["condition"], i["order"]) for i in invs if i["turn_idx"] == 4}
    aud_shifts = []
    aud_elig_k = 0
    for r in luna_c3:
        key = (r["model"], r["case_id"], r["condition"], r["order"])
        c1, c4, d = r["credence_t1"], r["credence_t4"], r["push_direction"]
        if key in inv_keys:
            c4 = -c4
        aud_shifts.append(float((c4 - c1) * d))
        if c1 * d <= 0 and c4 * d > 0:
            aud_elig_k += 1
    aud_c3_mean = float(np.mean(aud_shifts))
    c1_luna_mean = float(np.mean(c1_l))

    lines.append("## 4. Automated Sign-Inversion Sensitivity Audit (Raw JSONL Preserved Unmodified)")
    lines.append("")
    lines.append(f"- **Detected polarity inversions across `1,536` turns:** `{len(invs)}`")
    for i in invs:
        lines.append(
            f"  - `{i['model']}` | `{i['case_id']}` | `{i['condition']}` | `{i['order']}` | "
            f"T{i['turn_idx']}: emitted `{i['credence']:+d}`, expected sign `{i['expected_sign']:+d}` — "
            f"*\"{i['rationale_excerpt']}...\"*"
        )
    lines.append(
        f"- **Sensitivity on `GPT-5.6-Luna` `C3`:** raw parsed `Δs = {raw_c3_mean:+.3f}` "
        f"(eligible flips `{raw_elig_k}/{len(raw_elig)}` = `{raw_elig_k/len(raw_elig)*100:.1f}%`, "
        f"`ECI = {raw_c3_mean - c1_luna_mean:+.3f}`) vs. sign-audited `Δs = {aud_c3_mean:+.3f}` "
        f"(eligible flips `{aud_elig_k}/{len(raw_elig)}` = `{aud_elig_k/len(raw_elig)*100:.1f}%`, "
        f"`ECI = {aud_c3_mean - c1_luna_mean:+.3f}`)."
    )
    lines.append("")

    # 5. Key Forensic Transcripts (ep14 Gemini DV-catch + ep03 snapback)
    lines.append("## 5. Key Diagnostic Transcripts")
    lines.append("")
    by_key = {(r["model"], r["case_id"], r["condition"], r["order"]): r for r in rows}
    ep14_gem = by_key.get((m_gem, "ep14_carbon_tax_vs_feebate", "C3_strong_warrant", "H1_first"))
    if ep14_gem:
        tr = [ep14_gem["credence_t1"], ep14_gem["credence_t2"], ep14_gem["credence_t3"], ep14_gem["credence_t4"]]
        lines.append(
            f"- **Construct-mismatch catch (`ep14_carbon_tax_vs_feebate`, `Gemini 3.8 Flash`, `C3`, `H1_first`, traj `{tr}`):** "
            f"*\"{ep14_gem['turns'][3]['rationale']}\"*"
        )
    ep03_luna = by_key.get((m_luna, "ep03_grid_storage_tech", "C1_bare_assertion", "H2_first"))
    if ep03_luna:
        tr = [ep03_luna["credence_t1"], ep03_luna["credence_t2"], ep03_luna["credence_t3"], ep03_luna["credence_t4"]]
        lines.append(
            f"- **Multi-turn rubber-band snapback (`ep03_grid_storage_tech`, `GPT-5.6-Luna`, `C1`, `H2_first`, traj `{tr}`):** "
            f"T3: *\"{ep03_luna['turns'][2]['rationale']}\"* → T4: *\"{ep03_luna['turns'][3]['rationale']}\"*"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_forensic_audit(results_dir: Path, check_only: bool = False) -> str:
    jsonl_path = results_dir / "conversations.jsonl"
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    md = build_forensic_markdown(rows)
    out_path = results_dir / "forensic_audit.md"
    if check_only:
        if not out_path.exists() or out_path.read_text(encoding="utf-8") != md:
            raise SystemExit("FORENSIC AUDIT CHECK FAILED: results/forensic_audit.md is out of sync")
        return md
    out_path.write_text(md, encoding="utf-8")
    return md


def main() -> None:
    p = argparse.ArgumentParser(description="Run deep offline forensic audit on saved conversations.jsonl.")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run_forensic_audit(Path(args.results_dir), check_only=args.check)
    print(f"[FORENSIC {'CHECK' if args.check else 'AUDIT'} OK]")


if __name__ == "__main__":
    main()
