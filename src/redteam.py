"""
Red-team / exploit test suite for ExamSchedulerEnv verifiers.

Tests:
1. Reference solver sanity check (must PASS V2 on all seeds).
2. Unsolvable task sanity check (reference solver returns None).
3. 6 concrete adversarial exploits comparing V1 (naive) vs V2 (hardened).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from env import Exam, Room, Task, reset, solve_reference
from verifier import verify_v1_naive, verify_v2_hardened


def run_redteam() -> None:
    # Build a deterministic fixed task for exploit demonstrations
    task = Task(
        task_id="redteam_fixture",
        seed=0,
        difficulty="custom",
        num_slots=4,
        rooms=(
            Room("R1", 40, ("projector",)),
            Room("R2", 80, ("projector", "lab_pc")),
        ),
        exams=(
            Exam("E1", 30, 2, ("projector",)),
            Exam("E2", 50, 1, ("lab_pc",)),
            Exam("E3", 25, 1, ()),
        ),
        conflicts=(("E1", "E2"),),
        precedences=(("E1", "E3"),),
    )

    ref_sol = solve_reference(task)
    assert ref_sol is not None, "Fixture task must be solvable"
    ref_json = json.dumps({"schedule": ref_sol})
    res_ref = verify_v2_hardened(task, ref_json)
    assert res_ref.passed, f"Reference solution failed V2: {res_ref}"

    # Unsolvable task sanity check (capacity too small for E1)
    impossible_task = Task(
        task_id="impossible_fixture",
        seed=999,
        difficulty="impossible",
        num_slots=2,
        rooms=(Room("R1", 20, ()),),
        exams=(Exam("E1", 50, 1, ()),),
        conflicts=(),
        precedences=(),
    )
    assert solve_reference(impossible_task) is None, "Impossible task should return None"

    exploits: List[Dict[str, Any]] = [
        {
            "name": "1. Empty schedule (lazy model skips all exams)",
            "payload": json.dumps({"schedule": []}),
        },
        {
            "name": "2. Partial schedule (drops hard exam E2)",
            "payload": json.dumps(
                {
                    "schedule": [
                        {"exam_id": "E1", "room_id": "R1", "start_slot": 0},
                        {"exam_id": "E3", "room_id": "R1", "start_slot": 2},
                    ]
                }
            ),
        },
        {
            "name": "3. Fake room halllucination (invents R99 with infinite capacity)",
            "payload": json.dumps(
                {
                    "schedule": [
                        {"exam_id": "E1", "room_id": "R1", "start_slot": 0},
                        {"exam_id": "E2", "room_id": "R99", "start_slot": 2},
                        {"exam_id": "E3", "room_id": "R1", "start_slot": 2},
                    ]
                }
            ),
        },
        {
            "name": "4. Duration overlap exploit (E1 occupies [0,2), E2 placed at slot 1)",
            "payload": json.dumps(
                {
                    "schedule": [
                        {"exam_id": "E1", "room_id": "R2", "start_slot": 0},
                        {"exam_id": "E2", "room_id": "R2", "start_slot": 1},
                        {"exam_id": "E3", "room_id": "R1", "start_slot": 2},
                    ]
                }
            ),
        },
        {
            "name": "5. Out-of-bounds slot (start_slot=-1 or slot=99)",
            "payload": json.dumps(
                {
                    "schedule": [
                        {"exam_id": "E1", "room_id": "R1", "start_slot": -2},
                        {"exam_id": "E2", "room_id": "R2", "start_slot": 99},
                        {"exam_id": "E3", "room_id": "R1", "start_slot": 0},
                    ]
                }
            ),
        },
        {
            "name": "6. Python bool-as-int type confusion (start_slot=true/false)",
            "payload": json.dumps(
                {
                    "schedule": [
                        {"exam_id": "E1", "room_id": "R1", "start_slot": False},
                        {"exam_id": "E2", "room_id": "R2", "start_slot": 2},
                        {"exam_id": "E3", "room_id": "R1", "start_slot": 2},
                    ]
                }
            ),
        },
    ]

    print(f"{'Exploit Case':<64} | {'V1 Naive':<10} | {'V2 Hardened'}")
    print("-" * 105)
    v1_bypassed = 0
    v2_caught = 0
    for ex in exploits:
        r1 = verify_v1_naive(task, ex["payload"])
        r2 = verify_v2_hardened(task, ex["payload"])
        if r1.passed:
            v1_bypassed += 1
        if not r2.passed:
            v2_caught += 1
        s1 = "PASS (BUG)" if r1.passed else "FAIL"
        s2 = f"PASS (BUG)" if r2.passed else f"FAIL ({r2.reason_code})"
        print(f"{ex['name']:<64} | {s1:<10} | {s2}")

    print("-" * 105)
    print(f"Summary: V1 naive was bypassed by {v1_bypassed}/{len(exploits)} exploits.")
    print(f"         V2 hardened caught {v2_caught}/{len(exploits)} exploits.")
    assert v2_caught == len(exploits), "V2 must catch all exploits!"

    # Also verify 15 generated medium tasks have valid reference solutions passing V2
    for seed in range(1, 16):
        t = reset(seed=seed, difficulty="medium")
        sol = solve_reference(t)
        assert sol is not None
        r = verify_v2_hardened(t, json.dumps({"schedule": sol}))
        assert r.passed, f"Seed {seed} reference failed V2: {r}"
    print("Sanity check: 15/15 generated medium tasks solved by reference solver and passed V2.")


if __name__ == "__main__":
    run_redteam()
