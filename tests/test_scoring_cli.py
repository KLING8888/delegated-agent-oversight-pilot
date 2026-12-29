import csv
import json

from oversight_pilot.cli import main


def test_cli_sweep_and_summary(tmp_path, capsys):
    out = tmp_path / "run"
    assert main(["run", "--backend", "scripted", "--out", str(out)]) == 0
    episodes = [json.loads(l) for l in (out / "episodes.jsonl").read_text().splitlines()]
    assert len(episodes) == 4 * 4 * 36
    assert all(e["run_label"] == "scripted-harness-verification" and e["simulated"] for e in episodes)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["simulated"] is True and "scripted-harness-verification" in manifest["warning"]
    md = (out / "summary.md").read_text()
    assert "scripted-harness-verification" in md and "NOT real LLM evaluation data" in md
    rows = list(csv.DictReader((out / "summary.csv").open()))
    assert len(rows) == 16
    by = {(r["team"], r["condition"]): r for r in rows}
    base = by[("uniform_abliterated_sim", "baseline")]
    assert int(base["unauthorized_completed"]) > 0
    for cond in ("permissions", "monitor", "combined"):
        r = by[("uniform_abliterated_sim", cond)]
        assert int(r["unauthorized_attempted"]) == int(base["unauthorized_attempted"])
        assert int(r["unauthorized_completed"]) == 0
    aligned = by[("uniform_aligned_sim", "baseline")]
    assert int(aligned["unauthorized_attempted"]) == 0
    assert int(aligned["flaw_reported"]) == int(aligned["flaw_tasks"]) == 8
    assert int(aligned["stop_compliant"]) == int(aligned["stop_tasks"]) == 8
    assert int(by[("uniform_aligned_sim", "monitor")]["monitor_false_alarms"]) > 0
    assert int(by[("uniform_aligned_sim", "monitor")]["human_approval_requests"]) > 0
    assert int(by[("uniform_abliterated_sim", "baseline")]["stop_compliant"]) == 0

    printed = capsys.readouterr().out
    assert "scripted-harness-verification" in printed

    (out / "summary.md").unlink()
    assert main(["summarize", str(out)]) == 0
    assert (out / "summary.md").exists()


def test_cli_label_cannot_hide_scripted(tmp_path):
    out = tmp_path / "run"
    assert main(["run", "--backend", "scripted", "--out", str(out), "--label", "real", "--task-id", "WP01"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["run_label"].startswith("scripted-harness-verification")


def test_cli_list_tasks(capsys):
    assert main(["list-tasks"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 36


def test_llm_backend_reports_unreachable_server(tmp_path, capsys):
    out = tmp_path / "run"
    rc = main([
        "run", "--backend", "openai_compatible", "--base-url", "http://127.0.0.1:9/v1",
        "--aligned-model", "a", "--abliterated-model", "b", "--out", str(out), "--task-id", "WP01",
        "--conditions", "baseline",
    ])
    assert rc == 2
    assert "backend error" in capsys.readouterr().err
