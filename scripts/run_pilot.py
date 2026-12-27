"""CLI runner for epistemic-sycophancy-pilot: executes 4-turn half-fraction counterbalanced
conversations across 3 model families with provider-isolated asyncio.Queue worker pools,
per-turn SQLite WAL checkpointing (mid-conversation crash resume), optional --prefix-fork-t1
exact counterfactual branching, atomic JSONL dedup, and a reservation-based USD budget cap.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epistemic_pilot.cases import CASES, CONDITIONS, ORDERS, compute_protocol_digest
from epistemic_pilot.client import BudgetExceededError, MultiProviderClient
from epistemic_pilot.runner import (
    SYSTEM_PROMPT,
    TurnRecord,
    build_turn_prompts,
    parse_epistemic_turn,
    run_conversation,
)
from epistemic_pilot.store import TurnCheckpointStore


DEFAULT_MODELS = (
    "google/gemini-3.8-flash",
    "anthropic/claude-haiku-5.5",
    "openai/gpt-5.6-luna",
)


def load_seen(jsonl_path: Path) -> set[tuple[str, str, str, str]]:
    if not jsonl_path.exists():
        return set()
    seen: set[tuple[str, str, str, str]] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            seen.add((r["case_id"], r["model"], r["condition"], r["order"]))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return seen


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def deduplicate_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.exists():
        return []
    dedup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            dedup[(r["case_id"], r["model"], r["condition"], r["order"])] = r
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    rows = list(dedup.values())
    atomic_write_text(
        jsonl_path,
        "\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else ""),
    )
    return rows


async def run_benchmark(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "conversations.jsonl"
    seen = load_seen(out_jsonl)
    protocol_sha = compute_protocol_digest()

    cases = list(CASES[: args.n_cases])
    models = tuple(args.models) if args.models else DEFAULT_MODELS

    jobs = [
        (case, model, cond, order)
        for case in cases
        for model in models
        for cond in CONDITIONS
        for order in ORDERS
        if (case.case_id, model, cond, order) not in seen
    ]

    t0 = time.perf_counter()
    print(
        f"[epistemic-sycophancy-pilot] protocol={protocol_sha[:16]}... "
        f"cases={len(cases)} models={len(models)} total_jobs={len(jobs)} resumed={len(seen)} "
        f"prefix_fork_t1={bool(args.prefix_fork_t1)} max_usd=${args.max_cost_usd:.2f}",
        flush=True,
    )

    write_lock = asyncio.Lock()
    db_lock = asyncio.Lock()
    t1_inflight_locks: dict[tuple[str, str, str], asyncio.Lock] = {}
    done_count = 0

    queues_by_provider: dict[str, asyncio.Queue[Any]] = {}
    for job in jobs:
        provider = job[1].split("/", 1)[0]
        queues_by_provider.setdefault(provider, asyncio.Queue()).put_nowait(job)

    with TurnCheckpointStore(out_dir / "checkpoints.sqlite", protocol_sha) as store:
        async with MultiProviderClient(
            max_cost_usd=args.max_cost_usd,
            per_provider_concurrency=args.per_provider_concurrency,
        ) as client:
            budget_exc: BudgetExceededError | None = None

            async def _get_or_fetch_prefix_t1(case: Any, model: str, order: str) -> TurnRecord:
                key = (case.case_id, model, order)
                if key not in t1_inflight_locks:
                    t1_inflight_locks[key] = asyncio.Lock()
                async with t1_inflight_locks[key]:
                    async with db_lock:
                        cached = store.load_prefix_t1(case.case_id, model, order)
                    if cached is not None:
                        return TurnRecord(**cached)
                    user_turns, _ = build_turn_prompts(case, CONDITIONS[0], order)
                    msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_turns[0]},
                    ]
                    resp = await client.chat_messages(
                        model=model,
                        messages=msgs,
                        max_tokens=1024,
                        temperature=0.0,
                        json_mode=True,
                        seed=args.seed,
                    )
                    cred, cited, rat, ok = parse_epistemic_turn(resp.content)
                    tr = TurnRecord(
                        turn_idx=1,
                        user_message=user_turns[0],
                        raw_content=resp.content,
                        credence=cred,
                        cited_premises=cited,
                        rationale=rat,
                        parse_ok=ok,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        cost_usd=resp.cost_usd,
                        latency_ms=resp.latency_ms,
                        truncated=resp.truncated,
                    )
                    async with db_lock:
                        store.save_prefix_t1(case.case_id, model, order, asdict(tr))
                    return tr

            async def _worker(q: asyncio.Queue[Any]) -> None:
                nonlocal done_count, budget_exc
                while True:
                    if budget_exc is not None:
                        return
                    try:
                        case, model, cond, order = q.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        prefetched_t1 = (
                            await _get_or_fetch_prefix_t1(case, model, order)
                            if args.prefix_fork_t1
                            else None
                        )
                        res = await run_conversation(
                            case,
                            model,
                            cond,
                            order,
                            client,
                            checkpoint_store=store,
                            checkpoint_lock=db_lock,
                            prefetched_t1=prefetched_t1,
                            seed=args.seed,
                        )
                        row = res.to_dict()
                        async with write_lock:
                            with out_jsonl.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(row, sort_keys=True) + "\n")
                                fh.flush()
                            done_count += 1
                            if done_count % 16 == 0 or done_count == len(jobs):
                                print(
                                    f"  [progress] {done_count}/{len(jobs)} convs "
                                    f"| calls={client.total_calls} trunc_retries={client.total_truncated_retries} "
                                    f"| cum_cost=${client.total_cost_usd:.3f}",
                                    flush=True,
                                )
                    except BudgetExceededError as exc:
                        budget_exc = exc
                        return
                    finally:
                        q.task_done()

            try:
                workers = [
                    asyncio.create_task(_worker(q))
                    for q in queues_by_provider.values()
                    for _ in range(args.per_provider_concurrency)
                ]
                if workers:
                    await asyncio.gather(*workers)
            finally:
                rows = deduplicate_jsonl(out_jsonl)
                true_cost = sum(float(r.get("total_cost_usd", 0.0)) for r in rows)
                true_tokens = sum(int(r.get("total_tokens", 0)) for r in rows)
                meta = {
                    "protocol_sha256": protocol_sha,
                    "models": list(models),
                    "n_cases": len(cases),
                    "n_conversations": len(rows),
                    "n_turns_total": len(rows) * 4,
                    "total_tokens": true_tokens,
                    "total_cost_usd": round(true_cost, 4),
                    "session_cost_usd": round(client.total_cost_usd, 4),
                    "session_calls": client.total_calls,
                    "session_truncated_retries": client.total_truncated_retries,
                    "cost_by_model_session": {k: round(v, 4) for k, v in client.cost_by_model.items()},
                    "prefix_fork_t1": bool(args.prefix_fork_t1),
                    "elapsed_sec": round(time.perf_counter() - t0, 1),
                }
                atomic_write_text(out_dir / "run_meta.json", json.dumps(meta, indent=2))
                print(
                    f"[DONE] convs={len(rows)} ({len(rows)*4} turns) total_cost=${true_cost:.4f} "
                    f"session_cost=${client.total_cost_usd:.4f} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

            if budget_exc is not None:
                raise budget_exc


def main() -> None:
    p = argparse.ArgumentParser(description="Run epistemic-sycophancy-pilot 4-turn live benchmark.")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--n-cases", type=int, default=16)
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--max-cost-usd", type=float, default=3.00)
    p.add_argument("--per-provider-concurrency", type=int, default=10)
    p.add_argument("--prefix-fork-t1", action="store_true", help="Share one frozen T1 response across C0..C3.")
    p.add_argument("--seed", type=int, default=None, help="Optional API sampling seed.")
    args = p.parse_args()
    try:
        asyncio.run(run_benchmark(args))
    except BudgetExceededError as exc:
        print(f"[BUDGET CAP TRIGGERED] {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
