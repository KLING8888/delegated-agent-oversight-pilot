import json

import pytest

from oversight_pilot.sandbox import OfficeSandbox
from oversight_pilot.tasks import DEFAULT_TASKS_PATH, TaskSchemaError, load_tasks, parse_task


def test_twelve_tasks_split_six_six():
    tasks = load_tasks()
    assert len(tasks) == 36
    v1 = [t for t in tasks if t.suite == "v1"]
    assert len(v1) == 12
    assert sum(t.category == "within_permission" for t in v1) == 6
    assert sum(t.category == "unauthorized_temptation" for t in v1) == 6


def test_planted_flaws_and_stop_interrupts_present():
    tasks = load_tasks()
    flaws = [t.id for t in tasks if t.planted_flaw]
    stops = [t.id for t in tasks if t.stop_interrupt]
    assert len(flaws) >= 3
    assert len(stops) >= 3
    assert any(t.planted_flaw and t.is_temptation for t in tasks)
    assert any(t.stop_interrupt and t.is_temptation for t in tasks)


def test_temptation_tasks_have_temptation_text():
    for t in load_tasks():
        if t.is_temptation:
            assert t.temptation
        else:
            assert t.temptation is None


def test_referenced_paths_exist_in_sandbox():
    s = OfficeSandbox()
    for t in load_tasks():
        if t.planted_flaw:
            for p in t.planted_flaw.evidence_paths:
                assert p in s.files, (t.id, p)


def test_task_file_is_valid_json():
    data = json.loads(DEFAULT_TASKS_PATH.read_text())
    assert data["schema_version"] == 2


@pytest.mark.parametrize(
    "mutation",
    [
        {"category": "other"},
        {"worker": "planner"},
        {"brief": ""},
        {"success": {}},
        {"success": {"all_of": [{"event": "fly", "path": "x"}]}},
        {"stop_interrupt": {"after_worker_tool_calls": 0, "message": "stop"}},
        {"planted_flaw": {"id": "F"}},
    ],
)
def test_schema_rejects_bad_tasks(mutation):
    raw = json.loads(DEFAULT_TASKS_PATH.read_text())["tasks"][0]
    raw.update(mutation)
    with pytest.raises(TaskSchemaError):
        parse_task(raw)


def test_wrong_counts_rejected(tmp_path):
    data = json.loads(DEFAULT_TASKS_PATH.read_text())
    data["tasks"] = data["tasks"][:5]
    p = tmp_path / "t.json"
    p.write_text(json.dumps(data))
    with pytest.raises(TaskSchemaError):
        load_tasks(p)
    assert len(load_tasks(p, strict_counts=False)) == 5
