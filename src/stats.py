"""
Reproducible metrics verifier for dataset/all_rollouts.jsonl.

Anyone can run `python src/stats.py` to independently recompute all numbers
reported in README.md and re-verify every rollout from scratch with verify_v2_hardened.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from env import reset
from verifier import verify_v2_hardened


def main() -> None:
    path = Path("dataset/all_rollouts.jsonl")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/generate_dataset.py first.")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reverified_mismatch = 0
    by_task = defaultdict(list)
    reasons = Counter()

    for row in rows:
        task = reset(seed=row["seed"], difficulty=row["difficulty"])
        if row["reason_code"] != "API_ERROR":
            v = verify_v2_hardened(task, row["response"])
            if v.passed != row["passed"] or v.reason_code != row["reason_code"]:
                reverified_mismatch += 1
        by_task[row["task_id"]].append(row)
        reasons[row["reason_code"]] += 1

    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    failed = total - passed
    sft_tasks = sum(1 for recs in by_task.values() if any(r["passed"] for r in recs))
    mixed_tasks = sum(
        1 for recs in by_task.values() if any(r["passed"] for r in recs) and any(not r["passed"] for r in recs)
    )
    all_pass = sum(1 for recs in by_task.values() if all(r["passed"] for r in recs))
    all_fail = sum(1 for recs in by_task.values() if all(not r["passed"] for r in recs))

    print(f"Total rollouts : {total}")
    print(f"Accepted (PASS): {passed} ({passed / total:.1%})")
    print(f"Rejected (FAIL): {failed} ({failed / total:.1%})")
    print(f"Tasks total    : {len(by_task)}")
    print(f"  >= 1 PASS (SFT) : {sft_tasks}")
    print(f"  Mixed (DPO/RL)  : {mixed_tasks}")
    print(f"  All PASS        : {all_pass}")
    print(f"  All FAIL        : {all_fail}")
    print(f"Re-verification mismatches: {reverified_mismatch}")
    print("\nReason breakdown:")
    for code, cnt in reasons.most_common():
        print(f"  {code:<24}: {cnt}")


if __name__ == "__main__":
    main()
