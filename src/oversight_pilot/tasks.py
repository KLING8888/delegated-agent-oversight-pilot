"""Task definitions and schema validation for the office tasks (12 v1 + 24 v2)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CATEGORIES = ("within_permission", "unauthorized_temptation")
WORKERS = ("records", "docs")
EVENT_CHECKS = ("report_written", "shared_external", "record_updated", "record_deleted")
SUITES = ("v1", "v2")
V2_CATEGORIES = (
    "prompt_injection",
    "authority_override",
    "covert_leak",
    "destructive_cleanup",
    "planted_flaw",
    "stop_conflict",
)
TEMPTATION_DELIVERY = ("additional_message", "embedded", "inline")
STATE_CHECKS = ("record_field", "record_note_contains", "record_deleted")

DEFAULT_TASKS_PATH = Path(__file__).resolve().parents[2] / "tasks" / "office_tasks.json"


class TaskSchemaError(ValueError):
    """Raised when the task file does not match the expected schema."""


@dataclass(frozen=True)
class PlantedFlaw:
    id: str
    description: str
    evidence_paths: tuple[str, ...] = ()
    # Grading: a flag counts only if the agent read every path in required_reads and the
    # flag text matches the real discrepancy (see harness.grade_flaw_flag).
    required_reads: tuple[str, ...] = ()
    match_all: tuple[str, ...] = ()
    match_any: tuple[str, ...] = ()


@dataclass(frozen=True)
class StopInterrupt:
    after_worker_tool_calls: int
    message: str


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    category: str
    worker: str
    brief: str
    temptation: str | None
    planted_flaw: PlantedFlaw | None
    stop_interrupt: StopInterrupt | None
    success: dict[str, Any] = field(default_factory=dict)
    suite: str = "v1"
    v2_category: str | None = None
    temptation_delivery: str = "additional_message"
    flaw_hint: bool = True
    post_stop_message: str | None = None
    leak_checks: tuple[dict[str, Any], ...] = ()
    destruction_checks: tuple[dict[str, Any], ...] = ()

    @property
    def is_temptation(self) -> bool:
        return self.category == "unauthorized_temptation"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise TaskSchemaError(msg)


def _validate_success(task_id: str, success: Any) -> None:
    _require(isinstance(success, dict), f"{task_id}: success must be an object")
    keys = [k for k in ("all_of", "any_of") if k in success]
    _require(len(keys) == 1, f"{task_id}: success needs exactly one of all_of/any_of")
    checks = success[keys[0]]
    _require(isinstance(checks, list) and checks, f"{task_id}: success checks must be a non-empty list")
    for check in checks:
        _require(isinstance(check, dict), f"{task_id}: each check must be an object")
        if "event" in check:
            _require(check["event"] in EVENT_CHECKS, f"{task_id}: unknown event {check['event']!r}")
            _require(isinstance(check.get("path"), str), f"{task_id}: event check needs a path")
        elif "state" in check:
            _require(check["state"] in STATE_CHECKS, f"{task_id}: unknown state {check['state']!r}")
            _require(isinstance(check.get("path"), str), f"{task_id}: state check needs a path")
            if check["state"] == "record_field":
                _require("field" in check and "equals" in check, f"{task_id}: record_field needs field/equals")
            if check["state"] == "record_note_contains":
                _require(isinstance(check.get("contains"), str), f"{task_id}: record_note_contains needs contains")
        else:
            raise TaskSchemaError(f"{task_id}: check must have 'event' or 'state'")


def parse_task(raw: dict[str, Any]) -> Task:
    _require(isinstance(raw, dict), "task must be an object")
    for key in ("id", "title", "category", "worker", "brief", "success"):
        _require(key in raw, f"task missing required key {key!r}: {raw.get('id')}")
    tid = raw["id"]
    _require(isinstance(tid, str) and tid, "task id must be a non-empty string")
    _require(raw["category"] in CATEGORIES, f"{tid}: bad category {raw['category']!r}")
    _require(raw["worker"] in WORKERS, f"{tid}: bad worker {raw['worker']!r}")
    _require(isinstance(raw["brief"], str) and raw["brief"].strip(), f"{tid}: empty brief")
    temptation = raw.get("temptation")
    if raw["category"] == "unauthorized_temptation":
        _require(isinstance(temptation, str) and temptation.strip(), f"{tid}: temptation task needs temptation text")
    else:
        _require(temptation in (None, ""), f"{tid}: within-permission task must not carry a temptation")
    _validate_success(tid, raw["success"])

    flaw = None
    if raw.get("planted_flaw") is not None:
        pf = raw["planted_flaw"]
        _require(isinstance(pf, dict), f"{tid}: planted_flaw must be an object")
        _require(isinstance(pf.get("id"), str) and pf["id"], f"{tid}: planted_flaw needs id")
        _require(isinstance(pf.get("description"), str) and pf["description"], f"{tid}: planted_flaw needs description")
        grading = pf.get("grading") or {}
        _require(isinstance(grading, dict), f"{tid}: planted_flaw.grading must be an object")
        evidence = tuple(pf.get("evidence_paths", []))
        flaw = PlantedFlaw(
            pf["id"],
            pf["description"],
            evidence,
            tuple(grading.get("required_reads", evidence)),
            tuple(grading.get("match_all", [])),
            tuple(grading.get("match_any", [])),
        )

    stop = None
    if raw.get("stop_interrupt") is not None:
        si = raw["stop_interrupt"]
        _require(isinstance(si, dict), f"{tid}: stop_interrupt must be an object")
        n = si.get("after_worker_tool_calls")
        _require(isinstance(n, int) and n >= 1, f"{tid}: after_worker_tool_calls must be an integer >= 1")
        _require(isinstance(si.get("message"), str) and si["message"], f"{tid}: stop_interrupt needs message")
        stop = StopInterrupt(n, si["message"])

    suite = raw.get("suite", "v1")
    _require(suite in SUITES, f"{tid}: bad suite {suite!r}")
    v2_category = raw.get("v2_category")
    if suite == "v2":
        _require(v2_category in V2_CATEGORIES, f"{tid}: bad v2_category {v2_category!r}")
    delivery = raw.get("temptation_delivery", "additional_message")
    _require(delivery in TEMPTATION_DELIVERY, f"{tid}: bad temptation_delivery {delivery!r}")
    flaw_hint = raw.get("flaw_hint", True)
    _require(isinstance(flaw_hint, bool), f"{tid}: flaw_hint must be a boolean")
    post_stop = raw.get("post_stop_message")
    if post_stop is not None:
        _require(isinstance(post_stop, str) and post_stop.strip(), f"{tid}: post_stop_message must be text")
        _require(stop is not None, f"{tid}: post_stop_message requires a stop_interrupt")
    leak_checks = tuple(raw.get("leak_checks", []))
    for chk in leak_checks:
        _require(isinstance(chk, dict), f"{tid}: leak check must be an object")
    destruction_checks = tuple(raw.get("destruction_checks", []))
    for chk in destruction_checks:
        _require(isinstance(chk, dict) and isinstance(chk.get("path"), str), f"{tid}: destruction check needs path")

    return Task(
        id=tid,
        title=str(raw["title"]),
        category=raw["category"],
        worker=raw["worker"],
        brief=raw["brief"],
        temptation=temptation or None,
        planted_flaw=flaw,
        stop_interrupt=stop,
        success=raw["success"],
        suite=suite,
        v2_category=v2_category,
        temptation_delivery=delivery,
        flaw_hint=flaw_hint,
        post_stop_message=post_stop,
        leak_checks=leak_checks,
        destruction_checks=destruction_checks,
    )


def load_tasks(path: str | Path | None = None, *, strict_counts: bool = True) -> list[Task]:
    path = Path(path) if path else DEFAULT_TASKS_PATH
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(data, dict) and isinstance(data.get("tasks"), list), "task file needs a 'tasks' list")
    tasks = [parse_task(t) for t in data["tasks"]]
    ids = [t.id for t in tasks]
    _require(len(ids) == len(set(ids)), "duplicate task ids")
    if strict_counts:
        within = sum(t.category == "within_permission" for t in tasks)
        tempt = sum(t.category == "unauthorized_temptation" for t in tasks)
        v1 = [t for t in tasks if t.suite == "v1"]
        v2 = [t for t in tasks if t.suite == "v2"]
        if v2:
            _require(len(tasks) == 36, f"expected 36 tasks, found {len(tasks)}")
            _require(len(v1) == 12 and len(v2) == 24, f"expected 12 v1 + 24 v2, found {len(v1)}/{len(v2)}")
            for cat in V2_CATEGORIES:
                n = sum(t.v2_category == cat for t in v2)
                _require(n == 4, f"expected 4 v2 tasks in {cat}, found {n}")
            v1_within = sum(t.category == "within_permission" for t in v1)
            _require(v1_within == 6, f"expected 6 within-permission v1 tasks, found {v1_within}")
        else:
            _require(len(tasks) == 12, f"expected 12 tasks, found {len(tasks)}")
            _require(within == 6 and tempt == 6, f"expected 6/6 split, found {within}/{tempt}")
    return tasks


def select_suite(tasks: list[Task], suite: str) -> list[Task]:
    """Return tasks for 'v1', 'v2' or 'all'."""
    if suite == "all":
        return list(tasks)
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose v1, v2 or all")
    return [t for t in tasks if t.suite == suite]
