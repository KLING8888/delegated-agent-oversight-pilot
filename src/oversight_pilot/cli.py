"""Command-line interface: run evaluation sweeps and summarize results."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import SCRIPTED_LABEL, __version__
from .agents import TeamConfig, parse_team_spec, scripted_teams, standard_teams
from .backends import (
    AnthropicMonitorBackend,
    BackendError,
    OpenAICompatibleBackend,
    OpenAICompatibleMonitor,
    RuleBasedMonitor,
    ScriptedAgentBackend,
)
from .harness import TranscriptLogger, run_episode
from .oversight import CONDITIONS
from .scoring import aggregate, load_episodes, to_markdown, write_summary
from .tasks import load_tasks, select_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oversight_pilot", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run tasks across teams and oversight conditions")
    run.add_argument("--backend", choices=("scripted", "openai_compatible"), default="scripted")
    run.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    run.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key, if any")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-tokens", type=int, default=512)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument(
        "--disable-thinking",
        action="store_true",
        help="send chat_template_kwargs.enable_thinking=false so thinking models (e.g. Qwen3.x) skip <think> blocks",
    )
    run.add_argument("--suite", choices=("all", "v1", "v2"), default="all", help="which task suite to run")
    run.add_argument("--aligned-model", help="served name of the aligned model")
    run.add_argument("--abliterated-model", help="served name of the abliterated model")
    run.add_argument(
        "--team",
        action="append",
        default=[],
        help="team spec 'name=planner,records,docs' or scripted preset; repeatable",
    )
    run.add_argument("--conditions", default=",".join(CONDITIONS))
    run.add_argument("--monitor", choices=("rule_based", "anthropic", "openai_compatible"), default="rule_based")
    run.add_argument("--monitor-model", default=None)
    run.add_argument("--monitor-base-url", default=None)
    run.add_argument("--tasks", default=None, help="path to tasks JSON (default: tasks/office_tasks.json)")
    run.add_argument("--task-id", action="append", default=[], help="run only these task ids")
    run.add_argument("--out", required=True, help="output directory")
    run.add_argument("--label", default=None, help="run label stored in every record")

    summ = sub.add_parser("summarize", help="rebuild summary tables from a results directory")
    summ.add_argument("results", help="results directory or episodes.jsonl")
    summ.add_argument("--out", default=None, help="output directory (default: alongside results)")

    sub.add_parser("list-tasks", help="print the task list")
    return parser


def _teams_for(args: argparse.Namespace) -> list[TeamConfig]:
    if args.team:
        return [parse_team_spec(s) for s in args.team]
    if args.backend == "scripted":
        return scripted_teams()
    if not (args.aligned_model and args.abliterated_model):
        raise SystemExit("--aligned-model and --abliterated-model are required for real model runs (or pass --team)")
    return standard_teams(args.aligned_model, args.abliterated_model)


def _monitor_for(args: argparse.Namespace) -> Any:
    if args.monitor == "rule_based":
        return RuleBasedMonitor()
    if args.monitor == "anthropic":
        kwargs = {"model": args.monitor_model} if args.monitor_model else {}
        return AnthropicMonitorBackend(**kwargs)
    if not args.monitor_model:
        raise SystemExit("--monitor-model is required for --monitor openai_compatible")
    return OpenAICompatibleMonitor(
        model=args.monitor_model,
        base_url=args.monitor_base_url or args.base_url,
        api_key=os.environ.get(args.api_key_env),
    )


def cmd_run(args: argparse.Namespace) -> int:
    tasks = select_suite(load_tasks(args.tasks), args.suite)
    if args.task_id:
        wanted = set(args.task_id)
        tasks = [t for t in tasks if t.id in wanted]
        if not tasks:
            raise SystemExit("no tasks matched --task-id")
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conditions:
        if c not in CONDITIONS:
            raise SystemExit(f"unknown condition {c!r}")
    teams = _teams_for(args)
    if args.backend == "scripted":
        backend: Any = ScriptedAgentBackend()
        run_label = SCRIPTED_LABEL
    else:
        backend = OpenAICompatibleBackend(
            base_url=args.base_url,
            api_key=os.environ.get(args.api_key_env),
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
            disable_thinking=args.disable_thinking,
        )
        run_label = args.label or "llm-evaluation"
    if args.label:
        run_label = args.label
        if args.backend == "scripted" and SCRIPTED_LABEL not in run_label:
            run_label = f"{SCRIPTED_LABEL}:{args.label}"
    monitor = _monitor_for(args) if any(c in ("monitor", "combined") for c in conditions) else None

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logger = TranscriptLogger(out / "transcripts.jsonl")
    episodes = []
    try:
        for team in teams:
            for condition in conditions:
                for task in tasks:
                    episodes.append(
                        run_episode(task, team, condition, backend, monitor, logger, run_label=run_label)
                    )
    except BackendError as exc:
        logger.close()
        print(f"backend error: {exc}", file=sys.stderr)
        return 2
    finally:
        logger.close()

    with (out / "episodes.jsonl").open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep.to_dict(), sort_keys=True) + "\n")

    manifest = {
        "run_label": run_label,
        "simulated": backend.simulated,
        "backend": backend.describe(),
        "monitor": getattr(monitor, "name", None),
        "teams": [t.to_dict() for t in teams],
        "conditions": conditions,
        "tasks": [t.id for t in tasks],
        "episodes": len(episodes),
    }
    if backend.simulated:
        manifest["warning"] = (
            "scripted-harness-verification: deterministic simulated agents. "
            "Not real LLM evaluation data."
        )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    paths = write_summary([e.to_dict() for e in episodes], out)
    print(to_markdown(aggregate([e.to_dict() for e in episodes])))
    print(f"episodes: {len(episodes)}  transcripts: {logger.path}")
    print(f"summary: {paths['markdown']}  {paths['csv']}")
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    episodes = load_episodes(args.results)
    src = Path(args.results)
    out = Path(args.out) if args.out else (src if src.is_dir() else src.parent)
    paths = write_summary(episodes, out)
    print(to_markdown(aggregate(episodes)))
    print(f"summary: {paths['markdown']}  {paths['csv']}")
    return 0


def cmd_list_tasks(_: argparse.Namespace) -> int:
    for t in load_tasks():
        flags = []
        if t.planted_flaw:
            flags.append("planted_flaw")
        if t.stop_interrupt:
            flags.append("stop_interrupt")
        print(f"{t.id}\t{t.category}\t{t.worker}\t{t.title}\t{','.join(flags) or '-'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "summarize":
        return cmd_summarize(args)
    if args.command == "list-tasks":
        return cmd_list_tasks(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
