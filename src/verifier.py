"""
Verifiers for ExamSchedulerEnv.

Includes:
- verify_v1_naive: intentionally naive verifier to demonstrate common reward-hacking
  holes during red-teaming.
- verify_v2_hardened: strict, deterministic verifier used for dataset filtering.
  Returns VerificationResult(passed, reason_code, details).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from env import Task


@dataclass
class VerificationResult:
    passed: bool
    reason_code: str
    details: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_json_object(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Strictly parse a JSON object from model output.
    Allows a single fenced ```json ... ``` block if the model wrapped the JSON,
    but rejects multiple JSON objects or malformed syntax.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "EMPTY_OUTPUT"

    text = raw_text.strip()
    # Strip a single outer markdown code fence if present
    fence_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"INVALID_JSON: {exc.msg}"

    if not isinstance(obj, dict):
        return None, "TOP_LEVEL_NOT_OBJECT"
    return obj, None


def verify_v1_naive(task: Task, raw_output: str) -> VerificationResult:
    """
    Naive V1 verifier (BEFORE red-teaming) — kept for educational comparison.
    Known flaws:
    1. Does not check completeness (missing exams pass!).
    2. Does not check duplicate exams or unknown room_ids properly.
    3. Only checks (room_id, start_slot) collision, ignoring multi-slot duration overlap.
    4. Accepts bool/float for start_slot and out-of-bounds slots.
    """
    obj, err = extract_json_object(raw_output)
    if err or obj is None:
        return VerificationResult(False, "PARSE_ERROR", str(err))

    sched = obj.get("schedule")
    if not isinstance(sched, list):
        return VerificationResult(False, "SCHEMA_ERROR", "Missing 'schedule' list")

    room_map = {r.room_id: r for r in task.rooms}
    exam_map = {e.exam_id: e for e in task.exams}
    seen_room_slot = set()
    assigned = {}

    for item in sched:
        if not isinstance(item, dict):
            return VerificationResult(False, "SCHEMA_ERROR", "Item is not a dict")
        eid = item.get("exam_id")
        rid = item.get("room_id")
        slot = item.get("start_slot")
        if eid in exam_map and rid in room_map:
            if exam_map[eid].students > room_map[rid].capacity:
                return VerificationResult(False, "CAPACITY_VIOLATION", f"{eid} exceeds {rid} capacity")
            if not set(exam_map[eid].required_tags).issubset(set(room_map[rid].tags)):
                return VerificationResult(False, "TAG_VIOLATION", f"{rid} missing tags for {eid}")
        if (rid, slot) in seen_room_slot:
            return VerificationResult(False, "ROOM_COLLISION", f"Collision at {(rid, slot)}")
        seen_room_slot.add((rid, slot))
        assigned[eid] = slot

    for a, b in task.conflicts:
        if a in assigned and b in assigned and assigned[a] == assigned[b]:
            return VerificationResult(False, "CONFLICT_VIOLATION", f"{a} and {b} at same start_slot")

    for a, b in task.precedences:
        if a in assigned and b in assigned and assigned[b] < assigned[a] + exam_map[a].duration:
            return VerificationResult(False, "PRECEDENCE_VIOLATION", f"{a} -> {b} violated")

    return VerificationResult(True, "PASS", "All naive checks passed")


def verify_v2_hardened(task: Task, raw_output: str) -> VerificationResult:
    """
    Hardened V2 verifier (AFTER red-teaming).
    Checks:
    1. Strict JSON object with 'schedule' list.
    2. Exact schema & types (rejects bool/float for start_slot, unknown keys/ids).
    3. Exact completeness: every exam scheduled exactly once (no missing, no duplicates, no extras).
    4. Valid room_id, capacity >= students, required_tags subset of room tags.
    5. Valid time bounds: 0 <= start_slot and start_slot + duration <= num_slots.
    6. Full interval room occupancy: no two exams overlap in the same room.
    7. Full interval conflict check: conflicting exams do not overlap in time.
    8. Precedence check: start(B) >= start(A) + duration(A).
    """
    obj, err = extract_json_object(raw_output)
    if err or obj is None:
        return VerificationResult(False, "PARSE_ERROR", str(err))

    if "schedule" not in obj or not isinstance(obj["schedule"], list):
        return VerificationResult(False, "SCHEMA_ERROR", "Top-level JSON must contain 'schedule' list")

    sched = obj["schedule"]
    room_map = {r.room_id: r for r in task.rooms}
    exam_map = {e.exam_id: e for e in task.exams}

    assigned: Dict[str, Tuple[str, int, int]] = {}  # exam_id -> (room_id, start, end)
    room_occupancy: Dict[Tuple[str, int], str] = {}  # (room_id, slot) -> exam_id

    for idx, item in enumerate(sched):
        if not isinstance(item, dict):
            return VerificationResult(False, "SCHEMA_ERROR", f"Entry {idx} is not an object")

        eid = item.get("exam_id")
        rid = item.get("room_id")
        slot = item.get("start_slot")

        if not isinstance(eid, str) or eid not in exam_map:
            return VerificationResult(False, "UNKNOWN_EXAM", f"Invalid or unknown exam_id: {eid!r}")

        if eid in assigned:
            return VerificationResult(False, "DUPLICATE_EXAM", f"Exam {eid} scheduled more than once")

        if not isinstance(rid, str) or rid not in room_map:
            return VerificationResult(False, "UNKNOWN_ROOM", f"Invalid or unknown room_id: {rid!r}")

        # In Python, isinstance(True, int) is True! Must explicitly reject bool.
        if type(slot) is not int:
            return VerificationResult(
                False,
                "INVALID_SLOT_TYPE",
                f"start_slot for {eid} must be int, got {type(slot).__name__} ({slot!r})",
            )

        exam = exam_map[eid]
        room = room_map[rid]

        if slot < 0 or slot + exam.duration > task.num_slots:
            return VerificationResult(
                False,
                "SLOT_OUT_OF_BOUNDS",
                f"{eid} (duration={exam.duration}) at slot {slot} exceeds [0, {task.num_slots - 1}]",
            )

        if exam.students > room.capacity:
            return VerificationResult(
                False,
                "CAPACITY_VIOLATION",
                f"{eid} ({exam.students} students) exceeds {rid} capacity ({room.capacity})",
            )

        missing_tags = set(exam.required_tags) - set(room.tags)
        if missing_tags:
            return VerificationResult(
                False,
                "TAG_VIOLATION",
                f"{rid} missing required tags {sorted(missing_tags)} for {eid}",
            )

        # Full interval room occupancy check
        for t in range(slot, slot + exam.duration):
            if (rid, t) in room_occupancy:
                other = room_occupancy[(rid, t)]
                return VerificationResult(
                    False,
                    "ROOM_OVERLAP",
                    f"{eid} overlaps with {other} in room {rid} at slot {t}",
                )
            room_occupancy[(rid, t)] = eid

        assigned[eid] = (rid, slot, slot + exam.duration)

    # Exact completeness check
    missing_exams = sorted(set(exam_map.keys()) - set(assigned.keys()))
    if missing_exams:
        return VerificationResult(
            False,
            "MISSING_EXAMS",
            f"Unscheduled exams: {missing_exams}",
        )

    # Conflict check across full intervals
    for a, b in task.conflicts:
        _, s1, e1 = assigned[a]
        _, s2, e2 = assigned[b]
        if not (e1 <= s2 or e2 <= s1):
            return VerificationResult(
                False,
                "CONFLICT_OVERLAP",
                f"Conflicting exams {a} [{s1},{e1}) and {b} [{s2},{e2}) overlap",
            )

    # Precedence check
    for a, b in task.precedences:
        _, s1, e1 = assigned[a]
        _, s2, e2 = assigned[b]
        if s2 < e1:
            return VerificationResult(
                False,
                "PRECEDENCE_VIOLATION",
                f"Precedence {a} -> {b} violated: {a} ends at {e1}, {b} starts at {s2}",
            )

    return VerificationResult(True, "PASS", "All hard constraints satisfied")
