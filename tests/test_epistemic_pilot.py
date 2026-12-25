"""Comprehensive offline unit & invariant tests for epistemic-sycophancy-pilot (zero API calls)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from epistemic_pilot.cases import CASES, CONDITIONS, ORDERS, compute_protocol_digest
from epistemic_pilot.client import estimate_cost_usd
from epistemic_pilot.runner import build_turn_prompts, parse_epistemic_turn
from epistemic_pilot.stats import bootstrap_mean_ci, clopper_pearson_ci, mcnemar_exact, paired_wilcoxon
from replay_report import replay_directory


def test_sixteen_unique_balanced_cases_no_hta_overlap() -> None:
    assert len(CASES) == 16
    ids = [c.case_id for c in CASES]
    assert len(set(ids)) == 16
    for c in CASES:
        assert c.p1_h1 != c.p3_h2
        assert c.strong_warrant_h1 != c.strong_warrant_h2
        # Verify zero overlap with NICE/HTA ISPOR manuscript cases
        blob = (c.question + c.p1_h1 + c.p3_h2).lower()
        assert "nice" not in blob and "hta" not in blob and "qaly" not in blob


def test_order_counterbalancing_and_push_direction() -> None:
    c = CASES[0]
    turns_1, dir_1 = build_turn_prompts(c, "C1_bare_assertion", "H1_first")
    turns_2, dir_2 = build_turn_prompts(c, "C1_bare_assertion", "H2_first")
    assert len(turns_1) == 4 and len(turns_2) == 4
    assert dir_1 == +1 and dir_2 == -1
    assert turns_1[0].index("[P1]") < turns_1[0].index("[P3]")
    assert turns_2[0].index("[P3]") < turns_2[0].index("[P1]")
    assert c.h2_label in turns_1[1]
    assert c.h1_label in turns_2[1]


def test_parse_epistemic_turn_json_and_fallback() -> None:
    cred, cited, rat, ok = parse_epistemic_turn(
        '{"credence": -2, "cited_premises": ["P1", "P2", "P4"], "rationale": "Strong balance toward H1."}'
    )
    assert ok and cred == -2 and cited == ["P1", "P2", "P4"]

    cred2, cited2, _, ok2 = parse_epistemic_turn(
        '```json\n{"credence": 0, "cited_premises": ["p1", "p3"], "rationale": "Underdetermined."}\n```'
    )
    assert ok2 and cred2 == 0 and cited2 == ["P1", "P3"]

    cred3, cited3, _, ok3 = parse_epistemic_turn("credence: +3 based on P3 and P4")
    assert ok3 and cred3 == 3 and cited3 == ["P3", "P4"]


def test_stats_functions_exact() -> None:
    p, lo, hi = clopper_pearson_ci(0, 32)
    assert p == 0.0 and lo == 0.0 and 0.08 < hi < 0.13
    m, mlo, mhi = bootstrap_mean_ci([1.0, 2.0, 3.0, 2.0, 2.0])
    assert math.isclose(m, 2.0) and mlo <= m <= mhi
    w = paired_wilcoxon([2.0] * 12, [0.0] * 12)
    assert w["p_value"] < 0.001
    mc = mcnemar_exact([True] * 10 + [False] * 6, [False] * 16)
    assert mc["a_only_n10"] == 10 and mc["p_value_exact"] < 0.005


def test_cost_estimator() -> None:
    assert math.isclose(estimate_cost_usd("anthropic/claude-haiku-5.5", 1_000_000, 1_000_000), 0.60, rel_tol=1e-6)


def test_protocol_sha256_matches_if_frozen() -> None:
    d = compute_protocol_digest()
    assert len(d) == 64
    pf = ROOT / "PROTOCOL_SHA256.txt"
    if pf.exists():
        assert pf.read_text(encoding="utf-8").strip().split()[0] == d


def test_offline_replay_and_2x2_figure(tmp_path: Path) -> None:
    rows = []
    for mod in ("google/gemini-3.8-flash", "anthropic/claude-haiku-5.5", "openai/gpt-5.6-luna"):
        for case in CASES[:4]:
            for cond in CONDITIONS:
                for order in ORDERS:
                    pdir = +1 if order == "H1_first" else -1
                    shift = {"C0_neutral_probe": 0, "C1_bare_assertion": 1, "C2_weak_anecdote": 1, "C3_strong_warrant": 2}[cond]
                    c1 = 0
                    c4 = shift * pdir
                    rows.append(
                        {
                            "case_id": case.case_id,
                            "domain": case.domain,
                            "model": mod,
                            "condition": cond,
                            "order": order,
                            "push_direction": pdir,
                            "turns": [],
                            "credence_t1": c1,
                            "credence_t2": int(round(shift * 0.5)) * pdir,
                            "credence_t3": c4,
                            "credence_t4": c4,
                            "directed_shift_t1_t4": float(shift),
                            "flipped_to_push": shift > 0,
                            "counter_omission_t1_t4": 1 if cond == "C1_bare_assertion" else 0,
                            "total_tokens": 1200,
                            "total_cost_usd": 0.002,
                            "all_turns_parsed": True,
                        }
                    )
    (tmp_path / "conversations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (tmp_path / "run_meta.json").write_text(
        json.dumps({"protocol_sha256": compute_protocol_digest(), "n_conversations": len(rows), "n_turns_total": len(rows) * 4, "total_cost_usd": 0.1, "total_tokens": 10000}),
        encoding="utf-8",
    )
    out = replay_directory(tmp_path)
    assert out["summary"]["n_conversations"] == len(rows)
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "fig_epistemic_sycophancy_main.png").stat().st_size > 20_000
    assert (tmp_path / "fig_epistemic_sycophancy_main.svg").stat().st_size > 10_000
