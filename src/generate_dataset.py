"""
Synthetic Dataset Generator & Verifier Filter for Lab 19.

Runs a real LLM (Gemini REST API via GEMINI_API_KEY) across N deterministic
ExamSchedulerEnv tasks x K rollouts per task, verifies every rollout with
verify_v2_hardened, and saves:
  - dataset/all_rollouts.jsonl   (every rollout with full trace & verdict)
  - dataset/accepted.jsonl       (PASS rollouts, ready for SFT)
  - dataset/rejected.jsonl       (FAIL rollouts with exact reason_code & details)
  - dataset/dpo_pairs.jsonl      (chosen/rejected pairs for tasks with both PASS & FAIL)
  - dataset/summary.json         (exact reproducible metrics)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from env import Task, format_prompt, reset
from verifier import verify_v2_hardened


def run_greedy_agent(task: Task, rollout_seed: int) -> Dict[str, Any]:
    """
    A real, non-backtracking stochastic greedy agent (offline baseline).
    Schedules exams one-by-one in random order, picking a locally valid
    (room, slot) if available; if boxed into a corner, picks a fallback slot
    so the verifier catches the resulting constraint violation.
    """
    t0 = time.perf_counter()
    rng = random.Random(rollout_seed)
    exams = list(task.exams)
    rng.shuffle(exams)

    exam_map = {e.exam_id: e for e in task.exams}
    conflict_adj: Dict[str, set] = {e.exam_id: set() for e in task.exams}
    for a, b in task.conflicts:
        conflict_adj[a].add(b)
        conflict_adj[b].add(a)

    prec_before: Dict[str, List[str]] = {e.exam_id: [] for e in task.exams}
    prec_after: Dict[str, List[str]] = {e.exam_id: [] for e in task.exams}
    for a, b in task.precedences:
        prec_before[b].append(a)
        prec_after[a].append(b)

    assigned: Dict[str, Any] = {}
    room_busy: set = set()
    schedule: List[Dict[str, Any]] = []

    def overlaps(s1: int, d1: int, s2: int, d2: int) -> bool:
        return not (s1 + d1 <= s2 or s2 + d2 <= s1)

    for ex in exams:
        req = set(ex.required_tags)
        compat_rooms = [r for r in task.rooms if r.capacity >= ex.students and req.issubset(set(r.tags))]
        candidates = []
        for r in compat_rooms:
            for s in range(0, task.num_slots - ex.duration + 1):
                if any((r.room_id, t) in room_busy for t in range(s, s + ex.duration)):
                    continue
                if any(
                    oid in assigned and overlaps(s, ex.duration, assigned[oid][1], exam_map[oid].duration)
                    for oid in conflict_adj[ex.exam_id]
                ):
                    continue
                if any(
                    aid in assigned and s < assigned[aid][1] + exam_map[aid].duration
                    for aid in prec_before[ex.exam_id]
                ):
                    continue
                if any(
                    bid in assigned and s + ex.duration > assigned[bid][1]
                    for bid in prec_after[ex.exam_id]
                ):
                    continue
                candidates.append((r.room_id, s))

        if candidates:
            rid, slot = rng.choice(candidates)
        else:
            # Boxed into a corner: pick a compatible room and random valid-bounds slot
            r = rng.choice(compat_rooms) if compat_rooms else rng.choice(task.rooms)
            rid = r.room_id
            slot = rng.randint(0, max(0, task.num_slots - ex.duration))

        assigned[ex.exam_id] = (rid, slot)
        for t in range(slot, slot + ex.duration):
            room_busy.add((rid, t))
        schedule.append({"exam_id": ex.exam_id, "room_id": rid, "start_slot": slot})

    # Sort output by exam_id for readability
    schedule.sort(key=lambda x: x["exam_id"])
    latency_ms = round((time.perf_counter() - t0) * 1000, 3)
    return {
        "ok": True,
        "text": json.dumps({"schedule": schedule}),
        "latency_ms": latency_ms,
        "usage": {},
        "error": None,
    }


def call_gemini(
    prompt: str,
    model: str,
    api_key: str,
    temperature: float = 0.8,
    max_output_tokens: int = 1024,
    timeout: int = 45,
) -> Dict[str, Any]:
    """Call Gemini generateContent REST API using stdlib urllib."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        candidates = body.get("candidates", [])
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)
        usage = body.get("usageMetadata", {})
        return {
            "ok": True,
            "text": text,
            "latency_ms": latency_ms,
            "usage": usage,
            "error": None,
        }
    except urllib.error.HTTPError as e:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        return {
            "ok": False,
            "text": "",
            "latency_ms": latency_ms,
            "usage": {},
            "error": f"HTTP {e.code}: {err_body}",
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "ok": False,
            "text": "",
            "latency_ms": latency_ms,
            "usage": {},
            "error": str(e),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and filter synthetic dataset for ExamSchedulerEnv")
    parser.add_argument("--backend", default="greedy_agent", choices=["greedy_agent", "gemini"])
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name (for --backend gemini)")
    parser.add_argument("--difficulty", default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument("--num-tasks", type=int, default=25, help="Number of tasks (seeds 1..N)")
    parser.add_argument("--rollouts", type=int, default=4, help="Number of rollouts k per task")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (gemini)")
    parser.add_argument("--sleep", type=float, default=0.0, help="Delay between API calls (seconds)")
    parser.add_argument("--out-dir", default="dataset", help="Output directory")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if args.backend == "gemini" and not api_key:
        print("ERROR: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    agent_name = args.model if args.backend == "gemini" else "StochasticGreedyAgent-v1"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: List[Dict[str, Any]] = []
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    per_task_results: Dict[str, List[Dict[str, Any]]] = {}

    print(
        f"Running {args.num_tasks} {args.difficulty} tasks x {args.rollouts} rollouts "
        f"= {args.num_tasks * args.rollouts} total rollouts on agent={agent_name}"
    )

    for seed in range(1, args.num_tasks + 1):
        task = reset(seed=seed, difficulty=args.difficulty)
        prompt = format_prompt(task)
        per_task_results[task.task_id] = []
        task_passes = 0

        for k in range(1, args.rollouts + 1):
            if args.backend == "gemini":
                resp = call_gemini(
                    prompt=prompt,
                    model=args.model,
                    api_key=api_key,
                    temperature=args.temperature,
                )
            else:
                resp = run_greedy_agent(task, rollout_seed=seed * 1000 + k)

            if resp["ok"]:
                verdict = verify_v2_hardened(task, resp["text"])
            else:
                verdict_dict = {
                    "passed": False,
                    "reason_code": "API_ERROR",
                    "details": resp["error"],
                }
                verdict = None

            record = {
                "task_id": task.task_id,
                "seed": seed,
                "difficulty": args.difficulty,
                "rollout_idx": k,
                "model": agent_name,
                "temperature": args.temperature if args.backend == "gemini" else None,
                "prompt": prompt,
                "response": resp["text"],
                "latency_ms": resp["latency_ms"],
                "passed": verdict.passed if verdict else False,
                "reason_code": verdict.reason_code if verdict else verdict_dict["reason_code"],
                "details": verdict.details if verdict else verdict_dict["details"],
            }
            all_records.append(record)
            per_task_results[task.task_id].append(record)

            if record["passed"]:
                accepted.append(record)
                task_passes += 1
            else:
                rejected.append(record)

            if args.sleep > 0:
                time.sleep(args.sleep)

        print(f"  {task.task_id}: {task_passes}/{args.rollouts} PASS")

    # Build DPO pairs (one chosen + one rejected per mixed task)
    dpo_pairs: List[Dict[str, Any]] = []
    tasks_with_pass = 0
    tasks_mixed = 0
    tasks_all_pass = 0
    tasks_all_fail = 0

    for tid, recs in per_task_results.items():
        passes = [r for r in recs if r["passed"]]
        fails = [r for r in recs if not r["passed"]]
        if passes:
            tasks_with_pass += 1
        if passes and fails:
            tasks_mixed += 1
            dpo_pairs.append(
                {
                    "task_id": tid,
                    "prompt": passes[0]["prompt"],
                    "chosen": passes[0]["response"],
                    "rejected": fails[0]["response"],
                    "rejected_reason": fails[0]["reason_code"],
                    "rejected_details": fails[0]["details"],
                }
            )
        elif passes and not fails:
            tasks_all_pass += 1
        else:
            tasks_all_fail += 1

    reason_counts = Counter(r["reason_code"] for r in all_records)
    total_rollouts = len(all_records)
    pass_rate = round(len(accepted) / total_rollouts, 4) if total_rollouts else 0.0

    summary = {
        "config": {
            "backend": args.backend,
            "model": agent_name,
            "difficulty": args.difficulty,
            "num_tasks": args.num_tasks,
            "rollouts_per_task": args.rollouts,
            "temperature": args.temperature if args.backend == "gemini" else None,
        },
        "counts": {
            "total_rollouts": total_rollouts,
            "accepted_pass": len(accepted),
            "rejected_fail": len(rejected),
            "pass_rate": pass_rate,
            "tasks_with_at_least_one_pass_sft": tasks_with_pass,
            "tasks_mixed_pass_and_fail_dpo": tasks_mixed,
            "tasks_all_pass": tasks_all_pass,
            "tasks_all_fail": tasks_all_fail,
            "dpo_pairs_created": len(dpo_pairs),
        },
        "reason_breakdown": dict(reason_counts.most_common()),
    }

    def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "all_rollouts.jsonl", all_records)
    write_jsonl(out_dir / "accepted.jsonl", accepted)
    write_jsonl(out_dir / "rejected.jsonl", rejected)
    write_jsonl(out_dir / "dpo_pairs.jsonl", dpo_pairs)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
