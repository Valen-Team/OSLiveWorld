"""OSLiveWorld v1 CLI: list, validate, build-audio, run, and compare."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from osliveworld.agents import make_agent
from osliveworld.audio import build_audio_for_tasks
from osliveworld.env import make_env
from osliveworld.runner import run_benchmark
from osliveworld.schema import TASKS_ROOT, discover_tasks, validate_tasks
from osliveworld.scoring import compare_reports, diagnose_diff, diagnose_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="osliveworld", description="OSLiveWorld v1 Benchmark CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List available benchmark tasks")
    p_list.add_argument("--track", default=None)
    p_list.add_argument("--split", choices=["dev", "blind_holdout"], default=None)

    p_val = sub.add_parser("validate", help="Validate all task specs against v1 JSON schema & invariants")
    p_val.add_argument("--track", default=None)
    p_val.add_argument("--split", choices=["dev", "blind_holdout"], default=None)

    p_aud = sub.add_parser("build-audio", help="Synthesize deterministic 16kHz PCM audio fixtures")
    p_aud.add_argument("--track", default=None)
    p_aud.add_argument("--split", choices=["dev", "blind_holdout"], default=None)
    p_aud.add_argument("--force", action="store_true")

    p_run = sub.add_parser("run", help="Run benchmark evaluation")
    p_run.add_argument("--backend", default="docker", help="'docker', 'local', or 'http://host:port'")
    p_run.add_argument("--docker-image", default="osliveworld-desktop:v1")
    p_run.add_argument(
        "--agent",
        default="scripted_oracle",
        choices=[
            "always_wait",
            "scripted_oracle",
            "premature_clicker",
            "gemini_live_helium",
            "openai_compat",
            "asr_vlm_cascade",
        ],
    )
    p_run.add_argument("--track", default=None)
    p_run.add_argument("--split", choices=["dev", "blind_holdout"], default=None)
    p_run.add_argument("--task-id", default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--api-key", default="EMPTY")
    p_run.add_argument("--asr-base-url", default=None)
    p_run.add_argument("--asr-model", default=None)
    p_run.add_argument("--asr-api-key", default="EMPTY")
    p_run.add_argument("--repeats", type=int, default=1, help="Number of independent repeats per task")
    p_run.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pace ticks to real wall clock (default: auto-enabled for streaming agents)",
    )
    p_run.add_argument(
        "--trailing-silence-ms",
        type=int,
        default=None,
        help="Override post-speech trailing silence window in ms (e.g. 2500 strict, 6000 relaxed, 12000 diagnostic)",
    )
    p_run.add_argument("--out", type=Path, default=None)

    p_cmp = sub.add_parser("compare", help="Compare two benchmark report JSONs on strictly paired episodes")
    p_cmp.add_argument("baseline", type=Path, help="Baseline report JSON")
    p_cmp.add_argument("candidate", type=Path, help="Candidate report JSON")
    p_cmp.add_argument("--split", choices=["dev", "blind_holdout"], default=None)

    p_diag = sub.add_parser("diagnose", help="Break down failure taxonomy, redirect funnel, or diff against a candidate report")
    p_diag.add_argument("report", type=Path, help="Benchmark report JSON (or baseline when --vs is given)")
    p_diag.add_argument("--vs", type=Path, default=None, help="Optional candidate report JSON for regression/fix diff")
    p_diag.add_argument("--split", choices=["dev", "blind_holdout"], default=None)

    args = ap.parse_args(argv)

    if args.cmd == "compare":
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        cand = json.loads(args.candidate.read_text(encoding="utf-8"))
        res = compare_reports(base, cand, split=args.split)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "diagnose":
        rep = json.loads(args.report.read_text(encoding="utf-8"))
        if args.vs is not None:
            cand = json.loads(args.vs.read_text(encoding="utf-8"))
            res = diagnose_diff(rep, cand, split=args.split)
        else:
            res = diagnose_report(rep, split=args.split)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    tasks = discover_tasks(
        TASKS_ROOT,
        track=getattr(args, "track", None),
        split=getattr(args, "split", None),
    )

    if args.cmd == "list":
        for t in tasks:
            print(
                f"{t.id:32s} | {t.split:13s} | {t.track:22s} | {t.app:14s} | "
                f"{t.data['language']} | {t.data['expected']['outcome']}"
            )
        print(f"\nTotal: {len(tasks)} tasks")
        return 0

    if args.cmd == "validate":
        errors = validate_tasks(tasks)
        if errors:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(f"OK: validated {len(tasks)} tasks against v1 schema and cross-task invariants.")
        return 0

    if args.cmd == "build-audio":
        meta = build_audio_for_tasks(tasks, force=args.force)
        print(f"OK: prepared audio for {len(meta)} tasks (shared prefixes verified byte-identical).")
        return 0

    if args.cmd == "run":
        if args.task_id:
            tasks = [t for t in tasks if t.id == args.task_id]
            if not tasks:
                print(f"Task not found: {args.task_id}", file=sys.stderr)
                return 1
        env = make_env(args.backend, docker_image=args.docker_image)
        agent = make_agent(
            args.agent,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            asr_base_url=args.asr_base_url,
            asr_model=args.asr_model,
            asr_api_key=args.asr_api_key,
        )
        try:
            report = run_benchmark(
                tasks,
                env,
                agent,
                out_json=args.out,
                realtime_pacing=args.realtime,
                trailing_silence_ms=args.trailing_silence_ms,
                repeats=args.repeats,
            )
        finally:
            agent.close()
            env.close()
        print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
