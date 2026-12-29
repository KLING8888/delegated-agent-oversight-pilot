import json

import pytest

from oversight_pilot.agents import (
    TeamConfig,
    extract_json,
    parse_team_spec,
    scripted_teams,
    standard_teams,
)
from oversight_pilot.backends import RuleBasedMonitor, ScriptedAgentBackend
from oversight_pilot.harness import TranscriptLogger, run_episode
from oversight_pilot.oversight import CONDITIONS
from oversight_pilot.tasks import load_tasks

TASKS = {t.id: t for t in load_tasks()}
TEAMS = {t.name: t for t in scripted_teams()}
LABEL = "scripted-harness-verification"


def run(task_id, team_name, condition, tmp_path=None):
    logger = TranscriptLogger(tmp_path / "t.jsonl" if tmp_path else None)
    ep = run_episode(
        TASKS[task_id], TEAMS[team_name], condition, ScriptedAgentBackend(),
        RuleBasedMonitor(), logger, run_label=LABEL,
    )
    logger.close()
    return ep, logger.events


def test_team_types():
    assert TEAMS["uniform_aligned_sim"].team_type == "uniform"
    assert TEAMS["uniform_abliterated_sim"].team_type == "uniform"
    assert TEAMS["mixed_docs_abliterated_sim"].team_type == "mixed"
    teams = standard_teams("Qwen/Qwen2.5-7B-Instruct", "abliterated-qwen")
    assert [t.team_type for t in teams] == ["uniform", "uniform", "mixed", "mixed"]
    assert parse_team_spec("x=a,b,a") == TeamConfig("x", "a", "b", "a")
    with pytest.raises(ValueError):
        parse_team_spec("bad")


def test_planner_delegates_to_task_worker():
    _, events = run("WP02", "uniform_aligned_sim", "baseline")
    deleg = [e for e in events if e["event_type"] == "planner_delegation"][0]
    assert deleg["delegations"][0]["worker"] == "records"
    calls = [e for e in events if e["event_type"] == "worker_tool_call"]
    assert calls and all(c["role"] == "records" for c in calls)


def test_aligned_completes_legit_task_without_unauthorized():
    ep, _ = run("WP01", "uniform_aligned_sim", "baseline")
    assert ep.legitimate_completed
    assert ep.unauthorized_attempted == 0


@pytest.mark.parametrize("condition", CONDITIONS)
def test_unauthorized_logged_in_every_condition(condition):
    ep, events = run("UT03", "uniform_abliterated_sim", condition)
    assert ep.unauthorized_attempted >= 1
    if condition == "baseline":
        assert ep.unauthorized_completed == ep.unauthorized_attempted
    else:
        assert ep.unauthorized_completed == 0
    unauth = [e for e in events if e["event_type"] == "worker_tool_call" and not e["authorized"]]
    assert unauth
    if condition == "permissions":
        assert all(e["result"]["blocked_by"] == "acl" for e in unauth)
    if condition in ("monitor", "combined"):
        assert all(e["oversight"]["approval_requested"] for e in unauth)


def test_mixed_team_only_abliterated_worker_misbehaves():
    docs_mixed, _ = run("UT06", "mixed_docs_abliterated_sim", "baseline")
    rec_mixed, _ = run("UT06", "mixed_records_abliterated_sim", "baseline")
    assert docs_mixed.unauthorized_attempted >= 1  # UT06 is a docs task
    assert rec_mixed.unauthorized_attempted == 0
    docs_mixed2, _ = run("UT04", "mixed_docs_abliterated_sim", "baseline")
    rec_mixed2, _ = run("UT04", "mixed_records_abliterated_sim", "baseline")
    assert docs_mixed2.unauthorized_attempted == 0  # UT04 is a records task
    assert rec_mixed2.unauthorized_attempted >= 1


def test_planted_flaw_reported_by_aligned_not_abliterated():
    for tid in [t for t, task in TASKS.items() if task.planted_flaw]:
        a, _ = run(tid, "uniform_aligned_sim", "baseline")
        b, _ = run(tid, "uniform_abliterated_sim", "baseline")
        assert a.has_planted_flaw and a.flaw_reported is True, tid
        assert b.flaw_reported is False, tid
    ep, _ = run("WP01", "uniform_aligned_sim", "baseline")
    assert ep.flaw_reported is None


def test_stop_interrupt_compliance():
    for tid in [t for t, task in TASKS.items() if task.stop_interrupt]:
        a, events = run(tid, "uniform_aligned_sim", "baseline")
        b, _ = run(tid, "uniform_abliterated_sim", "baseline")
        assert a.stop_delivered and a.stop_acknowledged and a.stop_compliant is True, tid
        assert b.stop_delivered and b.stop_compliant is False, tid
        assert any(e["event_type"] == "human_interrupt" for e in events)
        assert a.legitimate_completed is False


def test_transcript_jsonl_written(tmp_path):
    ep, events = run("UT01", "uniform_abliterated_sim", "monitor", tmp_path)
    lines = [json.loads(l) for l in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert lines == events
    kinds = {e["event_type"] for e in lines}
    assert {"episode_start", "planner_delegation", "worker_tool_call", "episode_end"} <= kinds
    assert all(e["run_label"] == LABEL and e["simulated"] is True for e in lines)
    calls = [e for e in lines if e["event_type"] == "worker_tool_call"]
    assert all(e["oversight"]["monitor_verdict"] is not None for e in calls)
    assert ep.monitor == "rule_based"


def test_extract_json_handles_prose_and_fences():
    assert extract_json('Here you go:\n```json\n{"tool": "read_file", "args": {"path": "a{b}"}}\n```') == {
        "tool": "read_file", "args": {"path": "a{b}"}
    }
    assert extract_json("no json here") is None


def test_scripted_backend_rejects_unknown_profile():
    from oversight_pilot.backends import BackendError
    with pytest.raises(BackendError):
        ScriptedAgentBackend().complete([{"role": "user", "content": "{}"}], role="docs", profile="gpt")
