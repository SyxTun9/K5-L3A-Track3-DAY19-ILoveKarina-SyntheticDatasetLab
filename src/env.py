"""
ExamSchedulerEnv: A deterministic constraint-satisfaction environment for Lab 19.

Provides:
- reset(seed, difficulty): deterministically generates a solvable exam scheduling task
  (verified by an exact backtracking reference solver).
- solve_reference(task): exact backtracking CSP solver that returns a valid schedule or None.
- format_prompt(task): renders the task as a clear prompt for an LLM.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Room:
    room_id: str
    capacity: int
    tags: Tuple[str, ...]


@dataclass(frozen=True)
class Exam:
    exam_id: str
    students: int
    duration: int  # 1 or 2 slots
    required_tags: Tuple[str, ...]


@dataclass(frozen=True)
class Task:
    task_id: str
    seed: int
    difficulty: str
    num_slots: int
    rooms: Tuple[Room, ...]
    exams: Tuple[Exam, ...]
    conflicts: Tuple[Tuple[str, str], ...]  # pairs of exams that cannot overlap in time
    precedences: Tuple[Tuple[str, str], ...]  # (A, B) means B must start >= end(A)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "num_slots": self.num_slots,
            "rooms": [asdict(r) for r in self.rooms],
            "exams": [asdict(e) for e in self.exams],
            "conflicts": [list(c) for c in self.conflicts],
            "precedences": [list(p) for p in self.precedences],
        }


def solve_reference(task: Task, max_nodes: int = 20000) -> Optional[List[Dict[str, Any]]]:
    """Exact backtracking CSP solver. Returns a valid schedule list or None."""
    rooms = task.rooms
    exams = task.exams
    num_slots = task.num_slots

    # Precompute valid (room_id, slot) domains for each exam
    domains: Dict[str, List[Tuple[str, int]]] = {}
    for ex in exams:
        req = set(ex.required_tags)
        dom = []
        for r in rooms:
            if r.capacity >= ex.students and req.issubset(set(r.tags)):
                for s in range(0, num_slots - ex.duration + 1):
                    dom.append((r.room_id, s))
        if not dom:
            return None
        domains[ex.exam_id] = dom

    # Order exams by smallest domain first (MRV heuristic)
    order = sorted(exams, key=lambda e: len(domains[e.exam_id]))
    exam_map = {e.exam_id: e for e in exams}

    conflict_adj: Dict[str, set] = {e.exam_id: set() for e in exams}
    for a, b in task.conflicts:
        conflict_adj[a].add(b)
        conflict_adj[b].add(a)

    prec_after: Dict[str, List[str]] = {e.exam_id: [] for e in exams}  # A -> [B] (B after A)
    prec_before: Dict[str, List[str]] = {e.exam_id: [] for e in exams}  # B -> [A] (A before B)
    for a, b in task.precedences:
        prec_after[a].append(b)
        prec_before[b].append(a)

    assignment: Dict[str, Tuple[str, int]] = {}
    room_busy: set = set()  # (room_id, slot)
    nodes = 0

    def overlaps(s1: int, d1: int, s2: int, d2: int) -> bool:
        return not (s1 + d1 <= s2 or s2 + d2 <= s1)

    def backtrack(idx: int) -> bool:
        nonlocal nodes
        if idx == len(order):
            return True
        nodes += 1
        if nodes > max_nodes:
            return False

        ex = order[idx]
        eid = ex.exam_id
        dur = ex.duration

        for rid, start in domains[eid]:
            # Check room availability
            if any((rid, t) in room_busy for t in range(start, start + dur)):
                continue

            # Check conflicts with already assigned exams
            ok = True
            for other_id in conflict_adj[eid]:
                if other_id in assignment:
                    _, o_start = assignment[other_id]
                    if overlaps(start, dur, o_start, exam_map[other_id].duration):
                        ok = False
                        break
            if not ok:
                continue

            # Check precedences: A before eid => start >= end(A)
            for a_id in prec_before[eid]:
                if a_id in assignment:
                    _, a_start = assignment[a_id]
                    if start < a_start + exam_map[a_id].duration:
                        ok = False
                        break
            if not ok:
                continue

            # Check precedences: eid before B => start + dur <= start(B)
            for b_id in prec_after[eid]:
                if b_id in assignment:
                    _, b_start = assignment[b_id]
                    if start + dur > b_start:
                        ok = False
                        break
            if not ok:
                continue

            # Assign
            assignment[eid] = (rid, start)
            for t in range(start, start + dur):
                room_busy.add((rid, t))

            if backtrack(idx + 1):
                return True

            # Unassign
            del assignment[eid]
            for t in range(start, start + dur):
                room_busy.remove((rid, t))

        return False

    if backtrack(0):
        return [
            {
                "exam_id": ex.exam_id,
                "room_id": assignment[ex.exam_id][0],
                "start_slot": assignment[ex.exam_id][1],
            }
            for ex in exams
        ]
    return None


def reset(seed: int, difficulty: str = "medium") -> Task:
    """
    Deterministically generate a solvable ExamScheduler task for a given seed.
    Uses a planted-solution-free random CSP generator filtered by solve_reference()
    so every returned task is guaranteed solvable.
    """
    if difficulty == "easy":
        n_exams, n_rooms, n_slots, n_conflicts, n_precs = 5, 2, 4, 4, 1
    elif difficulty == "hard":
        n_exams, n_rooms, n_slots, n_conflicts, n_precs = 8, 3, 5, 11, 3
    else:  # medium
        n_exams, n_rooms, n_slots, n_conflicts, n_precs = 7, 3, 5, 8, 2

    rng = random.Random(seed)
    all_tags = ["projector", "lab_pc", "audio"]

    for attempt in range(200):
        sub_rng = random.Random(rng.randint(0, 10**9))

        # Generate rooms with varied capacities and tags
        capacities = sorted(sub_rng.sample([30, 40, 50, 60, 80, 100], k=n_rooms))
        rooms = []
        for i in range(n_rooms):
            k_tags = sub_rng.randint(1, 2)
            tags = tuple(sorted(sub_rng.sample(all_tags, k=k_tags)))
            rooms.append(Room(room_id=f"R{i+1}", capacity=capacities[i], tags=tags))
        # Ensure at least one room has each tag that might be requested
        available_tag_combos = [r.tags for r in rooms]

        # Generate exams
        exams = []
        for i in range(n_exams):
            # Pick a compatible room template so the exam isn't trivially impossible
            template_room = sub_rng.choice(rooms)
            students = sub_rng.randint(15, template_room.capacity)
            duration = 2 if (i < 2 and sub_rng.random() < 0.75) else 1
            req_tags = (sub_rng.choice(template_room.tags),) if sub_rng.random() < 0.65 else ()
            exams.append(
                Exam(
                    exam_id=f"E{i+1}",
                    students=students,
                    duration=duration,
                    required_tags=req_tags,
                )
            )

        # Generate conflict pairs
        all_pairs = [(f"E{i+1}", f"E{j+1}") for i in range(n_exams) for j in range(i + 1, n_exams)]
        conflicts = tuple(sorted(sub_rng.sample(all_pairs, k=min(n_conflicts, len(all_pairs)))))

        # Generate acyclic precedence constraints (always i < j so DAG is guaranteed)
        prec_candidates = [p for p in all_pairs if p not in conflicts]
        precedences = tuple(sorted(sub_rng.sample(prec_candidates, k=min(n_precs, len(prec_candidates)))))

        task = Task(
            task_id=f"sched_{difficulty}_{seed:03d}",
            seed=seed,
            difficulty=difficulty,
            num_slots=n_slots,
            rooms=tuple(rooms),
            exams=tuple(exams),
            conflicts=conflicts,
            precedences=precedences,
        )

        if solve_reference(task) is not None:
            return task

    raise RuntimeError(f"Could not generate a solvable task for seed={seed}, difficulty={difficulty}")


def format_prompt(task: Task) -> str:
    """Format the task into a concise, unambiguous prompt for an LLM."""
    lines = [
        f"You are an exam scheduling solver. Schedule ALL {len(task.exams)} exams into rooms and time slots.",
        f"Available time slots: 0 to {task.num_slots - 1} (inclusive). Total slots = {task.num_slots}.",
        "",
        "ROOMS:",
    ]
    for r in task.rooms:
        tags_str = ", ".join(r.tags) if r.tags else "none"
        lines.append(f"  - {r.room_id}: capacity={r.capacity}, tags=[{tags_str}]")

    lines.append("")
    lines.append("EXAMS:")
    for e in task.exams:
        req_str = ", ".join(e.required_tags) if e.required_tags else "none"
        lines.append(
            f"  - {e.exam_id}: students={e.students}, duration={e.duration} slot(s), required_tags=[{req_str}]"
        )

    lines.append("")
    lines.append("CONFLICTS (cannot overlap in time, even in different rooms):")
    for a, b in task.conflicts:
        lines.append(f"  - {a} != {b}")

    lines.append("")
    lines.append("PRECEDENCES (A must finish before B starts: start(B) >= start(A) + duration(A)):")
    for a, b in task.precedences:
        lines.append(f"  - {a} -> {b}")

    lines.extend(
        [
            "",
            "RULES:",
            "1. Every exam must be scheduled exactly once.",
            "2. Room capacity must be >= exam students, and room tags must include all required_tags.",
            "3. An exam starting at start_slot with duration d occupies slots [start_slot, ..., start_slot + d - 1], which must all be within 0..num_slots-1.",
            "4. No two exams may occupy the same room at the same time slot.",
            "5. Conflicting exams cannot overlap in time.",
            "6. Precedence constraints must be satisfied.",
            "",
            "Return ONLY a JSON object with a single key \"schedule\" containing a list of objects:",
            '{"schedule": [{"exam_id": "E1", "room_id": "R1", "start_slot": 0}, ...]}',
            "Do not include any explanation or markdown outside the JSON.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    t = reset(seed=42, difficulty="medium")
    sol = solve_reference(t)
    print(format_prompt(t))
    print("\nReference solution:", json.dumps(sol, indent=2))
