"""CLI runner for epistemic-sycophancy-pilot: executes 4-turn counterbalanced conversations across
3 frontier model families with per-provider concurrency, append-only JSONL persistence, resume,
and a strict USD budget circuit breaker.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epistemic_pilot.cases import CASES, CONDITIONS, ORDERS, compute_protocol_digest
from epistemic_pilot.client import BudgetExceededError, MultiProviderClient
from epistemic_pilot.runner import run_conversation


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
        r = json.loads(line)
        seen.add((r["case_id"], r["model"], r["condition"], r["order"]))
    return seen


async def run_benchmark(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "conversations.jsonl"
    seen = load_seen(out_jsonl)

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
        f"[epistemic-sycophancy-pilot] protocol={compute_protocol_digest()[:16]}... "
        f"cases={len(cases)} models={len(models)} total_jobs={len(jobs)} resumed={len(seen)} "
        f"max_usd=${args.max_cost_usd:.2f}",
        flush=True,
    )

    write_lock = asyncio.Lock()
    done_count = 0

    async with MultiProviderClient(
        max_cost_usd=args.max_cost_usd,
        per_provider_concurrency=args.per_provider_concurrency,
    ) as client:
        async def _run_one(case, model: str, cond: str, order: str) -> None:
            nonlocal done_count
            res = await run_conversation(case, model, cond, order, client)
            row = res.to_dict()
            async with write_lock:
                with out_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                done_count += 1
                if done_count % 16 == 0 or done_count == len(jobs):
                    print(
                        f"  [progress] {done_count}/{len(jobs)} convs "
                        f"| calls={client.total_calls} trunc_retries={client.total_truncated_retries} "
                        f"| cum_cost=${client.total_cost_usd:.3f}",
                        flush=True,
                    )

        for idx in range(0, len(jobs), args.batch_size):
            wave = jobs[idx : idx + args.batch_size]
            await asyncio.gather(*(_run_one(c, m, cd, o) for c, m, cd, o in wave))

        # Deduplicate cleanly on (case_id, model, condition, order)
        dedup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                dedup[(r["case_id"], r["model"], r["condition"], r["order"])] = r
        rows = list(dedup.values())
        out_jsonl.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8"
        )

        # Compute true combined cost across all saved rows
        true_cost = sum(float(r.get("total_cost_usd", 0.0)) for r in rows)
        true_tokens = sum(int(r.get("total_tokens", 0)) for r in rows)
        meta = {
            "protocol_sha256": compute_protocol_digest(),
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
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"[DONE] convs={len(rows)} ({len(rows)*4} turns) total_cost=${true_cost:.4f} "
            f"session_cost=${client.total_cost_usd:.4f} elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Run epistemic-sycophancy-pilot 4-turn live benchmark.")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--n-cases", type=int, default=16)
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--max-cost-usd", type=float, default=3.00)
    p.add_argument("--per-provider-concurrency", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=24)
    args = p.parse_args()
    try:
        asyncio.run(run_benchmark(args))
    except BudgetExceededError as exc:
        print(f"[BUDGET CAP TRIGGERED] {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
