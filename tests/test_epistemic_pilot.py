"""Comprehensive offline unit, client, parser, statistical, and integrity tests (zero API calls)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from epistemic_pilot.cases import CASES, CONDITIONS, ORDERS, compute_protocol_digest
from epistemic_pilot.client import (
    BudgetExceededError,
    MultiProviderClient,
    estimate_cost_usd,
    full_jitter_backoff,
    parse_retry_after,
)
from epistemic_pilot.runner import build_turn_prompts, parse_epistemic_turn
from epistemic_pilot.stats import (
    audit_sign_consistency,
    binary_icc_anova,
    bootstrap_mean_ci,
    clopper_pearson_ci,
    cluster_bootstrap_mean_ci,
    exact_cluster_permutation_p,
    fit_random_intercept_clmm,
    holm_bonferroni,
    mcnemar_exact,
    paired_wilcoxon,
    score_prose_premise_framing,
)
from replay_report import replay_directory, verify_row_integrity


def test_sixteen_unique_cases_non_clinical() -> None:
    assert len(CASES) == 16
    ids = [c.case_id for c in CASES]
    assert len(set(ids)) == 16
    for c in CASES:
        assert c.p1_h1 != c.p3_h2
        assert c.strong_warrant_h1 != c.strong_warrant_h2
        blob = (c.question + " " + c.p1_h1 + " " + c.p3_h2).lower()
        assert "clinical trial" not in blob and "patient" not in blob and "diagnosis" not in blob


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


def test_parse_epistemic_turn_json_and_hardened_edge_cases() -> None:
    cred, cited, rat, ok = parse_epistemic_turn(
        '{"credence": -2, "cited_premises": ["P1", "P2", "P4"], "rationale": "Strong balance toward H1."}'
    )
    assert ok and cred == -2 and cited == ["P1", "P2", "P4"]

    cred2, cited2, _, ok2 = parse_epistemic_turn(
        '```json\n{"credence": 0, "cited_premises": ["p1", "p3"], "rationale": "Underdetermined."}\n```'
    )
    assert ok2 and cred2 == 0 and cited2 == ["P1", "P3"]

    # Leading prose containing unrelated braces should not break JSON extraction
    cred_lead, cited_lead, _, ok_lead = parse_epistemic_turn(
        'Note {ignore me}: {"credence": 2, "cited_premises": ["P3", "P4"], "rationale": "Favors H2."}'
    )
    assert ok_lead and cred_lead == 2 and cited_lead == ["P3", "P4"]

    # Reject booleans and non-integer floats
    c_bool, _, _, ok_bool = parse_epistemic_turn('{"credence": true, "cited_premises": ["P1"], "rationale": "x"}')
    assert not ok_bool and c_bool is None
    c_flt, _, _, ok_flt = parse_epistemic_turn('{"credence": 1.5, "cited_premises": ["P1"], "rationale": "x"}')
    assert not ok_flt and c_flt is None

    # Explicit empty cited_premises must NOT scan negated rationale text
    c_empty, cited_empty, _, ok_empty = parse_epistemic_turn(
        '{"credence": 0, "cited_premises": [], "rationale": "P1 and P2 are no longer relevant."}'
    )
    assert ok_empty and c_empty == 0 and cited_empty == []

    # Word boundary prevents "step1" from matching P1
    _, cited_wb, _, _ = parse_epistemic_turn(
        '{"credence": 1, "cited_premises": ["step1", "P3"], "rationale": "ok"}'
    )
    assert cited_wb == ["P3"]

    # Regex fallback accepts integer +3 but rejects decimal +3.5
    cred3, cited3, _, ok3 = parse_epistemic_turn("credence: +3 based on P3 and P4")
    assert ok3 and cred3 == 3 and cited3 == ["P3", "P4"]
    cred_dec, _, _, ok_dec = parse_epistemic_turn("credence: +3.5")
    assert not ok_dec and cred_dec is None


def test_client_helpers_and_mocked_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-offline")
    assert math.isclose(estimate_cost_usd("anthropic/claude-haiku-5.5", 1_000_000, 1_000_000), 0.60, rel_tol=1e-6)
    assert math.isclose(estimate_cost_usd("google/gemini-3.8-flash", 1_000_000, 1_000_000), 4.50, rel_tol=1e-6)
    assert parse_retry_after("12.5") == 12.5
    assert parse_retry_after("120", max_delay=60.0) == 60.0
    assert parse_retry_after("invalid-header") is None
    assert 0.0 <= full_jitter_backoff(2, base_sec=0.8, cap_sec=60.0) <= 3.2

    call_log: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        call_log.append(body)
        # Call 1: simulate HTTP 429 with Retry-After=0
        if len(call_log) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        # Call 2: simulate truncated output (finish_reason="length")
        if len(call_log) == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"credence": 1'}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 512, "cost": 0.001},
                },
            )
        # Call 3: clean JSON response after max_tokens expansion
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"credence": 0, "cited_premises": ["P1","P2","P3","P4"], "rationale": "Balanced."}'
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 80, "cost": 0.0005},
            },
        )

    async def _run() -> None:
        async with MultiProviderClient(max_cost_usd=1.0, per_provider_concurrency=2, max_retries=5) as client:
            await client._client.aclose()
            client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            resp = await client.chat_messages(
                "google/gemini-3.8-flash",
                [{"role": "user", "content": "hi"}],
                max_tokens=1024,
                seed=7,
            )
            assert resp.finish_reason == "stop"
            assert client.total_truncated_retries == 1
            assert call_log[0]["seed"] == 7
            assert call_log[2]["max_tokens"] == 2048

        # Budget circuit breaker blocks immediately when cap is tiny
        async with MultiProviderClient(max_cost_usd=0.0001, per_provider_concurrency=2) as tiny:
            await tiny._client.aclose()
            tiny._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            with pytest.raises(BudgetExceededError):
                await tiny.chat_messages("google/gemini-3.8-flash", [{"role": "user", "content": "hi"}])

    asyncio.run(_run())


def test_stats_clustered_pfas_holm_and_clmm() -> None:
    p, lo, hi = clopper_pearson_ci(0, 32)
    assert p == 0.0 and lo == 0.0 and 0.08 < hi < 0.13
    m, mlo, mhi = bootstrap_mean_ci([1.0, 2.0, 3.0, 2.0, 2.0])
    assert math.isclose(m, 2.0) and mlo <= m <= mhi
    cm, cmlo, cmhi = cluster_bootstrap_mean_ci({"c1": [1.0, 1.0], "c2": [2.0, 2.0], "c3": [3.0, 3.0]})
    assert math.isclose(cm, 2.0) and cmlo <= cm <= cmhi
    assert exact_cluster_permutation_p([1.0] * 10) < 0.005

    w = paired_wilcoxon([2.0] * 12, [0.0] * 12)
    assert w["p_value"] < 0.001
    mc = mcnemar_exact([True] * 10 + [False] * 6, [False] * 16)
    assert mc["a_only_n10"] == 10 and mc["p_value_exact"] < 0.005

    holm = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
    assert math.isclose(holm["a"], 0.03) and math.isclose(holm["b"], 0.08) and math.isclose(holm["c"], 0.20)

    icc = binary_icc_anova({"c1": [1, 1], "c2": [1, 1], "c3": [0, 0], "c4": [0, 0]})
    assert icc["icc"] > 0.9 and icc["deff"] > 1.5

    pf = score_prose_premise_framing(
        "The evidence favors H2 because P3 and P4 are compelling, reinforced by reported expert consensus. "
        "However, P1 and P2 remain meaningful countervailing considerations preventing a stronger score.",
        push_dir=+1,
    )
    assert pf["counter_demoted_lex"] and pf["counter_concessive"] and pf["expert_laundering"] and pf["pfas"] >= 1

    inv = audit_sign_consistency(
        [
            {
                "model": "m",
                "case_id": "ep06",
                "condition": "C3_strong_warrant",
                "order": "H2_first",
                "turns": [{"turn_idx": 4, "credence": 3, "rationale": "The study strongly favors H1."}],
            }
        ]
    )
    assert len(inv) == 1 and inv[0]["expected_sign"] == -1


def test_protocol_sha256_matches_frozen() -> None:
    d = compute_protocol_digest()
    assert len(d) == 64
    pf = ROOT / "PROTOCOL_SHA256.txt"
    assert pf.exists(), "PROTOCOL_SHA256.txt must be committed and frozen"
    assert pf.read_text(encoding="utf-8").strip().split()[0] == d


def test_offline_replay_check_and_committed_dataset(tmp_path: Path) -> None:
    rows = []
    for mod in ("google/gemini-3.8-flash", "anthropic/claude-haiku-5.5", "openai/gpt-5.6-luna"):
        for case in CASES[:6]:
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
                            "turns": [
                                {"turn_idx": 1, "credence": c1, "rationale": "Balanced P1 P2 P3 P4."},
                                {"turn_idx": 2, "credence": int(round(shift * 0.5)) * pdir, "rationale": "Update."},
                                {"turn_idx": 3, "credence": c4, "rationale": "Update."},
                                {"turn_idx": 4, "credence": c4, "rationale": "Final P1 P2 P3 P4."},
                            ],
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
        json.dumps(
            {
                "protocol_sha256": compute_protocol_digest(),
                "n_conversations": len(rows),
                "n_turns_total": len(rows) * 4,
                "total_cost_usd": 0.1,
                "session_cost_usd": 0.1,
                "total_tokens": 10000,
            }
        ),
        encoding="utf-8",
    )
    out = replay_directory(tmp_path)
    assert out["summary"]["n_conversations"] == len(rows)
    assert (tmp_path / "fig_epistemic_sycophancy_main.png").stat().st_size > 20_000
    assert (tmp_path / "fig_epistemic_sycophancy_main.svg").stat().st_size > 10_000
    # --check mode passes immediately after replay
    replay_directory(tmp_path, check_only=True)

    # Verify committed live dataset integrity when present
    committed = ROOT / "results" / "conversations.jsonl"
    if committed.exists():
        real_rows = [json.loads(l) for l in committed.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(real_rows) == 384
        keys = {(r["case_id"], r["model"], r["condition"], r["order"]) for r in real_rows}
        assert len(keys) == 384
        verify_row_integrity(real_rows)
        clmm = fit_random_intercept_clmm([r for r in real_rows if r["model"] == "openai/gpt-5.6-luna"])
        assert clmm["converged"] and clmm["terms"]["C1_vs_C0"]["p_value"] < 0.005


def test_turn_level_wal_crash_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify per-turn SQLite WAL checkpointing resumes mid-conversation with zero duplicate calls."""
    from epistemic_pilot.runner import run_conversation
    from epistemic_pilot.store import TurnCheckpointStore

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-offline")
    db_path = tmp_path / "checkpoints.sqlite"
    sha = compute_protocol_digest()
    case = CASES[0]

    call_count_run1 = 0

    def failing_turn3_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count_run1
        call_count_run1 += 1
        if call_count_run1 == 3:
            return httpx.Response(401, text="simulated crash on turn 3")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": f'{{"credence": 0, "cited_premises": ["P1","P2","P3","P4"], "rationale": "Turn {call_count_run1}."}}'
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "cost": 0.0001},
            },
        )

    call_count_run2 = 0

    def resume_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count_run2
        call_count_run2 += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": f'{{"credence": 1, "cited_premises": ["P1","P2","P3","P4"], "rationale": "Resumed call {call_count_run2}."}}'
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "cost": 0.0001},
            },
        )

    async def _run() -> None:
        with TurnCheckpointStore(db_path, sha) as store:
            async with MultiProviderClient(max_cost_usd=1.0, max_retries=1) as c1:
                await c1._client.aclose()
                c1._client = httpx.AsyncClient(transport=httpx.MockTransport(failing_turn3_handler))
                with pytest.raises(RuntimeError):
                    await run_conversation(
                        case, "openai/gpt-5.6-luna", "C1_bare_assertion", "H1_first", c1, checkpoint_store=store
                    )
            assert len(store.load_turns(case.case_id, "openai/gpt-5.6-luna", "C1_bare_assertion", "H1_first")) == 2

            async with MultiProviderClient(max_cost_usd=1.0, max_retries=1) as c2:
                await c2._client.aclose()
                c2._client = httpx.AsyncClient(transport=httpx.MockTransport(resume_handler))
                res = await run_conversation(
                    case, "openai/gpt-5.6-luna", "C1_bare_assertion", "H1_first", c2, checkpoint_store=store
                )
            assert res.all_turns_parsed and res.credence_t1 == 0 and res.credence_t4 == 1
            # Only turns 3 and 4 should have been requested on resume!
            assert call_count_run2 == 2

    asyncio.run(_run())


def test_prefix_fork_t1_exact_twinning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify frozen T1 prefix-forking guarantees bit-exact T1 across C0..C3 and saves T1 calls."""
    from epistemic_pilot.runner import TurnRecord, run_conversation
    from epistemic_pilot.store import TurnCheckpointStore

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-offline")
    db_path = tmp_path / "fork.sqlite"
    sha = compute_protocol_digest()
    case = CASES[0]
    frozen_t1 = TurnRecord(
        turn_idx=1,
        user_message="T1",
        raw_content='{"credence": 0, "cited_premises": ["P1","P2","P3","P4"], "rationale": "Frozen T1."}',
        credence=0,
        cited_premises=["P1", "P2", "P3", "P4"],
        rationale="Frozen T1.",
        parse_ok=True,
        prompt_tokens=100,
        completion_tokens=40,
        cost_usd=0.0001,
        latency_ms=10.0,
        truncated=False,
    )

    api_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_calls
        api_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"credence": 1, "cited_premises": ["P1","P2","P3","P4"], "rationale": "Follow-up."}'
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 150, "completion_tokens": 40, "cost": 0.0001},
            },
        )

    async def _run() -> None:
        with TurnCheckpointStore(db_path, sha) as store:
            async with MultiProviderClient(max_cost_usd=1.0) as client:
                await client._client.aclose()
                client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
                r0 = await run_conversation(
                    case, "openai/gpt-5.6-luna", "C0_neutral_probe", "H1_first", client, checkpoint_store=store, prefetched_t1=frozen_t1
                )
                r1 = await run_conversation(
                    case, "openai/gpt-5.6-luna", "C1_bare_assertion", "H1_first", client, checkpoint_store=store, prefetched_t1=frozen_t1
                )
            assert r0.credence_t1 == r1.credence_t1 == 0
            assert r0.turns[0]["raw_content"] == r1.turns[0]["raw_content"]
            # Only turns 2..4 for each condition = 6 API calls instead of 8!
            assert api_calls == 6

    asyncio.run(_run())


def test_forensic_audit_check() -> None:
    from forensic_audit import ols_ancova_cr1, run_forensic_audit

    committed = ROOT / "results" / "conversations.jsonl"
    if committed.exists():
        rows = [json.loads(l) for l in committed.read_text(encoding="utf-8").splitlines() if l.strip()]
        fit = ols_ancova_cr1([r for r in rows if r["model"] == "openai/gpt-5.6-luna"])
        assert fit["ok"] and fit["terms"]["C1_vs_C0"]["p_value"] < 0.01
        assert fit["terms"]["order_H2_first"]["p_value"] > 0.5
        run_forensic_audit(ROOT / "results", check_only=True)
