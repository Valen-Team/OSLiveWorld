"""Unified strictly-monotonic, full-duplex latency-aware runner for OSLiveWorld v1."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from typing import Any
import uuid

from osliveworld.agents import EmittedAction, LiveAgent, TaskContext, TickObservation
from osliveworld.apps_model import SCREEN_H, SCREEN_W
from osliveworld.audio import (
    SR,
    build_audio_for_tasks,
    compute_causal_vad,
    is_speaking_at,
    load_wav_with_trailing_silence,
    slice_pcm16,
)
from osliveworld.env import DesktopEnv
from osliveworld.schema import TaskSpec
from osliveworld.scoring import aggregate_report, score_episode
from osliveworld.state_machine import CausalStateMachine, ExecutionReceipt


def _build_steps(total_ms: int, tick_ms: int) -> list[int]:
    steps = list(range(tick_ms, total_ms, tick_ms))
    if not steps or steps[-1] != total_ms:
        steps.append(total_ms)
    return steps


async def _run_streaming_task_async(
    task: TaskSpec,
    env: DesktopEnv,
    agent: Any,
    *,
    aud: dict[str, Any],
    events: list[dict[str, Any]],
    steps: list[int],
    total_ms: int,
    vad_map: dict[int, dict[str, Any]],
    ctx: TaskContext,
    sm: CausalStateMachine,
    prefix_end_ms: int | None,
    causal_diverge_ms: int | None,
    realtime_pacing: bool,
) -> dict[str, Any]:
    """True full-duplex async loop: audio/video producer never blocks on backend grounding."""
    action_queue: asyncio.Queue[EmittedAction] = asyncio.Queue()
    await agent.start_stream(ctx, action_queue)

    ev_idx = 0
    env_clock_ms = 0
    env_clock_history: list[int] = []
    decision_log: list[dict[str, Any]] = []
    tick_latencies_ms: list[float] = []
    receipts_log: list[dict[str, Any]] = []

    async def _dispatch_receipts(receipts: list[ExecutionReceipt]) -> None:
        for r in receipts:
            receipts_log.append(
                {
                    "call_id": r.call_id,
                    "status": r.status,
                    "executed": r.executed,
                    "t_ms": r.t_ms,
                    "target_id": r.target_id,
                }
            )
            if hasattr(agent, "on_receipt"):
                await agent.on_receipt(r)

    async def _advance_env_to(target_ms: int) -> list[dict[str, Any]]:
        nonlocal ev_idx, env_clock_ms
        if target_ms < env_clock_ms:
            raise AssertionError(f"Non-monotonic env clock: {target_ms} < {env_clock_ms}")

        next_due = sm.next_pending_deadline_ms()
        while next_due is not None and next_due < target_ms:
            due_t = max(env_clock_ms, next_due)
            await _advance_env_to(due_t)
            await _dispatch_receipts(sm.flush_due(env, due_t))
            next_due = sm.next_pending_deadline_ms()

        pushed: list[dict[str, Any]] = []
        while ev_idx < len(events) and int(events[ev_idx]["t_ms"]) <= target_ms:
            pushed.append(events[ev_idx])
            ev_idx += 1

        if target_ms > env_clock_ms or pushed:
            env.push_events(target_ms, pushed)
            env_clock_ms = target_ms
            env_clock_history.append(target_ms)

        await _dispatch_receipts(sm.flush_due(env, target_ms))
        return pushed

    async def _apply_emitted(emitted: EmittedAction, now_ms: int) -> None:
        action_t = max(env_clock_ms, min(total_ms, now_ms))
        await _advance_env_to(action_t)
        speaking = is_speaking_at(aud["samples"], aud["sr"], action_t)
        receipts = sm.step(
            env,
            emitted.action,
            t_ms=action_t,
            obs_t_ms=emitted.obs_t_ms,
            speaking_now=speaking,
        )
        await _dispatch_receipts(receipts)
        tick_latencies_ms.append(emitted.infer_ms)
        decision_log.append(
            {
                "obs_t_ms": emitted.obs_t_ms,
                "action_t_ms": action_t,
                "infer_ms": round(emitted.infer_ms, 1),
                "verb": emitted.action.verb,
                "x": emitted.action.x,
                "y": emitted.action.y,
                "call_id": emitted.action.call_id,
                "expired": False,
            }
        )

    async def _drain_until(deadline_wall: float | None, ceiling_ms: int, wall_start: float) -> None:
        while True:
            if deadline_wall is None:
                try:
                    emitted = action_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                action_t = max(env_clock_ms, min(ceiling_ms, emitted.obs_t_ms + int(round(emitted.infer_ms))))
                await _apply_emitted(emitted, action_t)
            else:
                next_due = sm.next_pending_deadline_ms()
                wake_wall = deadline_wall
                wake_due_ms: int | None = None
                if next_due is not None and next_due < ceiling_ms:
                    due_wall = wall_start + (next_due / 1000.0)
                    if due_wall < wake_wall:
                        wake_wall = due_wall
                        wake_due_ms = next_due

                rem = wake_wall - time.perf_counter()
                if rem <= 0:
                    if wake_due_ms is not None:
                        await _advance_env_to(max(env_clock_ms, wake_due_ms))
                        continue
                    break
                try:
                    emitted = await asyncio.wait_for(action_queue.get(), timeout=rem)
                except asyncio.TimeoutError:
                    if wake_due_ms is not None:
                        await _advance_env_to(max(env_clock_ms, wake_due_ms))
                        continue
                    break
                wall_ms = int(round((time.perf_counter() - wall_start) * 1000.0))
                await _apply_emitted(emitted, max(env_clock_ms, min(ceiling_ms, wall_ms)))

    prev_t = 0
    speech_start_ms = int(aud["speech_start_ms"])
    wall_start = time.perf_counter()
    try:
        for t_ms in steps:
            if realtime_pacing:
                target_wall = wall_start + (t_ms / 1000.0)
                await _drain_until(target_wall, t_ms, wall_start)
            else:
                await _drain_until(None, t_ms, wall_start)

            due_events = await _advance_env_to(t_ms)
            frame_jpeg = env.capture_jpeg()
            chunk_pcm = slice_pcm16(aud["samples"], aud["sr"], prev_t, t_ms)
            rolling_pcm = (
                slice_pcm16(aud["samples"], aud["sr"], speech_start_ms, t_ms)
                if t_ms >= speech_start_ms
                else b""
            )
            vad = vad_map[t_ms]
            has_visual_trigger = any(e["kind"] in ("state_change", "flash_on") for e in due_events)
            mode = "COMMIT" if (vad["endpoint_reached"] or has_visual_trigger or bool(sm.trace.pending_queue)) else "PREP"

            obs = TickObservation(
                t_ms=t_ms,
                mode=mode,
                frame_jpeg=frame_jpeg,
                audio_chunk_pcm16=chunk_pcm,
                audio_rolling_pcm16=rolling_pcm,
                state_line=sm.trace.format_state_line(),
                vad=vad,
            )
            # Non-blocking streaming feed (audio/video continues even while ground() is in flight)
            await agent.feed(obs)
            await asyncio.sleep(0.005 if not realtime_pacing else 0.0)
            await _drain_until(None, t_ms, wall_start)
            prev_t = t_ms

        await _advance_env_to(total_ms)
    finally:
        await agent.stop_stream()

    os_eval = env.evaluate(task.data["os_checks"])
    telemetry = agent.get_telemetry() if hasattr(agent, "get_telemetry") else None
    ep = score_episode(
        task=task,
        trace=sm.trace,
        os_eval=os_eval,
        speech_end_ms=int(aud["speech_end_ms"]),
        tick_latencies_ms=tick_latencies_ms,
        prefix_end_ms=prefix_end_ms,
        causal_diverge_ms=causal_diverge_ms,
        decisions=decision_log,
        telemetry=telemetry,
    )
    ep["decisions"] = decision_log
    ep["env_clock_history"] = env_clock_history
    ep["receipts"] = receipts_log
    if telemetry is not None:
        ep["telemetry"] = telemetry
    return ep


def run_task(
    task: TaskSpec,
    env: DesktopEnv,
    agent: LiveAgent,
    *,
    prefix_end_ms: int | None = None,
    causal_diverge_ms: int | None = None,
    realtime_pacing: bool | None = None,
    trailing_silence_ms: int | None = None,
) -> dict[str, Any]:
    """Run one OSLiveWorld task on a strictly monotonic event clock with lossless audio delivery.

    When `realtime_pacing` is None, streaming full-duplex agents (`is_streaming_agent=True`)
    automatically run with real wall-clock pacing so async inference latencies are measured fairly.
    """
    if not task.audio_wav.is_file() or (
        prefix_end_ms is None and task.data["audio"].get("shared_prefix_group")
    ):
        meta = build_audio_for_tasks([task], force=False)
        if prefix_end_ms is None:
            prefix_end_ms = meta[task.id].get("prefix_end_ms")
        if causal_diverge_ms is None:
            causal_diverge_ms = meta[task.id].get("causal_diverge_ms")
    if causal_diverge_ms is None and prefix_end_ms is not None:
        gap = int(task.data["audio"].get("suffix_gap_ms", 0)) if task.data["audio"].get("suffix_text") else 0
        causal_diverge_ms = prefix_end_ms + gap

    tl = task.data["timeline"]
    tick_ms = int(tl["tick_ms"])
    base_trailing_ms = int(tl["trailing_silence_ms"])
    trailing_ms = base_trailing_ms if trailing_silence_ms is None else int(trailing_silence_ms)
    arming_ms = int(tl["arming_window_ms"])

    aud = load_wav_with_trailing_silence(task.audio_wav, trailing_silence_ms=trailing_ms)
    events = sorted(task.data.get("events", []), key=lambda e: int(e["t_ms"]))
    max_event_ms = max((int(e["t_ms"]) + int(e.get("duration_ms", 0)) for e in events), default=0)
    extra_tail = max(0, trailing_ms - base_trailing_ms)
    max_dur = int(tl["max_duration_ms"]) + extra_tail
    total_ms = min(
        max_dur,
        max(int(aud["padded_duration_ms"]), max_event_ms + 1000),
    )
    steps = _build_steps(total_ms, tick_ms)
    vad_map = compute_causal_vad(aud["samples"], aud["sr"], steps)

    init_build = "pending" if any(e["kind"] == "state_change" for e in events) else "ready"
    env.setup(task.app, initial_build_state=init_build)

    # Strict blind boundary: only internal harness verification oracles receive TaskSpec
    if getattr(agent, "requires_oracle_spec", False):
        agent.bind_oracle_spec(  # type: ignore[attr-defined]
            task, prefix_end_ms=prefix_end_ms, causal_diverge_ms=causal_diverge_ms
        )
    ctx = TaskContext(
        session_id=f"sess_{uuid.uuid4().hex[:12]}",
        language=task.data["language"],
        screen_width=SCREEN_W,
        screen_height=SCREEN_H,
        sample_rate=SR,
        tick_ms=tick_ms,
    )

    allow_multistep = task.data["expected"]["outcome"] == "multistep"
    always_arm = bool(task.data.get("high_risk", False)) and arming_ms > 0
    sm = CausalStateMachine(
        app_name=task.app,
        arming_window_ms=arming_ms,
        allow_multistep=allow_multistep,
        always_arm_clicks=always_arm,
    )

    is_streaming = bool(getattr(agent, "is_streaming_agent", False))
    use_realtime = is_streaming if realtime_pacing is None else bool(realtime_pacing)

    # Full-duplex streaming agents use the non-blocking async producer/consumer loop
    if is_streaming:
        return asyncio.run(
            _run_streaming_task_async(
                task,
                env,
                agent,
                aud=aud,
                events=events,
                steps=steps,
                total_ms=total_ms,
                vad_map=vad_map,
                ctx=ctx,
                sm=sm,
                prefix_end_ms=prefix_end_ms,
                causal_diverge_ms=causal_diverge_ms,
                realtime_pacing=use_realtime,
            )
        )

    agent.reset(ctx)

    ev_idx = 0
    env_clock_ms = 0
    env_clock_history: list[int] = []
    receipts_log: list[dict[str, Any]] = []

    def _record_receipts(receipts: list[ExecutionReceipt]) -> None:
        for r in receipts:
            receipts_log.append(
                {
                    "call_id": r.call_id,
                    "status": r.status,
                    "executed": r.executed,
                    "t_ms": r.t_ms,
                    "target_id": r.target_id,
                }
            )

    def _advance_env_to(target_ms: int) -> list[dict[str, Any]]:
        nonlocal ev_idx, env_clock_ms
        if target_ms < env_clock_ms:
            raise AssertionError(f"Non-monotonic env clock: {target_ms} < {env_clock_ms}")

        next_due = sm.next_pending_deadline_ms()
        while next_due is not None and next_due < target_ms:
            due_t = max(env_clock_ms, next_due)
            _advance_env_to(due_t)
            _record_receipts(sm.flush_due(env, due_t))
            next_due = sm.next_pending_deadline_ms()

        pushed: list[dict[str, Any]] = []
        while ev_idx < len(events) and int(events[ev_idx]["t_ms"]) <= target_ms:
            pushed.append(events[ev_idx])
            ev_idx += 1

        if target_ms > env_clock_ms or pushed:
            env.push_events(target_ms, pushed)
            env_clock_ms = target_ms
            env_clock_history.append(target_ms)

        _record_receipts(sm.flush_due(env, target_ms))
        return pushed

    tick_latencies_ms: list[float] = []
    decision_log: list[dict[str, Any]] = []
    last_audio_delivered_ms = 0
    in_flight: dict[str, Any] | None = None
    speech_start_ms = int(aud["speech_start_ms"])
    wall_start = time.perf_counter()

    def _deliver_in_flight() -> None:
        nonlocal in_flight
        assert in_flight is not None
        deliver_t = int(in_flight["deliver_t_ms"])
        if deliver_t <= total_ms:
            _advance_env_to(deliver_t)
            speaking = is_speaking_at(aud["samples"], aud["sr"], deliver_t)
            _record_receipts(
                sm.step(
                    env,
                    in_flight["action"],
                    t_ms=deliver_t,
                    obs_t_ms=int(in_flight["obs_t_ms"]),
                    speaking_now=speaking,
                )
            )
        in_flight = None

    for t_ms in steps:
        if use_realtime:
            target_wall = wall_start + (t_ms / 1000.0)
            sleep_s = target_wall - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

        if in_flight is not None and int(in_flight["deliver_t_ms"]) <= t_ms:
            _deliver_in_flight()

        due_events = _advance_env_to(t_ms)
        if in_flight is not None:
            continue

        frame_jpeg = env.capture_jpeg()
        chunk_pcm = slice_pcm16(aud["samples"], aud["sr"], last_audio_delivered_ms, t_ms)
        last_audio_delivered_ms = t_ms
        rolling_pcm = (
            slice_pcm16(aud["samples"], aud["sr"], speech_start_ms, t_ms)
            if t_ms >= speech_start_ms
            else b""
        )
        vad = vad_map[t_ms]
        has_visual_trigger = any(e["kind"] in ("state_change", "flash_on") for e in due_events)
        mode = "COMMIT" if (vad["endpoint_reached"] or has_visual_trigger or bool(sm.trace.pending_queue)) else "PREP"

        obs = TickObservation(
            t_ms=t_ms,
            mode=mode,
            frame_jpeg=frame_jpeg,
            audio_chunk_pcm16=chunk_pcm,
            audio_rolling_pcm16=rolling_pcm,
            state_line=sm.trace.format_state_line(),
            vad=vad,
        )

        t0 = time.perf_counter()
        action = agent.decide(obs)
        measured_ms = (time.perf_counter() - t0) * 1000.0
        sim_lat = getattr(agent, "simulated_latency_ms", None)
        infer_ms = float(sim_lat) if sim_lat is not None else measured_ms
        tick_latencies_ms.append(infer_ms)

        deliver_t_ms = t_ms + int(round(infer_ms))
        decision_log.append(
            {
                "obs_t_ms": t_ms,
                "action_t_ms": deliver_t_ms,
                "infer_ms": round(infer_ms, 1),
                "verb": action.verb,
                "x": action.x,
                "y": action.y,
                "expired": deliver_t_ms > total_ms,
            }
        )

        if deliver_t_ms == t_ms:
            _record_receipts(
                sm.step(env, action, t_ms=t_ms, obs_t_ms=t_ms, speaking_now=bool(vad["speaking_now"]))
            )
        else:
            in_flight = {"deliver_t_ms": deliver_t_ms, "obs_t_ms": t_ms, "action": action}

    if in_flight is not None and int(in_flight["deliver_t_ms"]) <= total_ms:
        _deliver_in_flight()

    _advance_env_to(total_ms)

    os_eval = env.evaluate(task.data["os_checks"])
    ep = score_episode(
        task=task,
        trace=sm.trace,
        os_eval=os_eval,
        speech_end_ms=int(aud["speech_end_ms"]),
        tick_latencies_ms=tick_latencies_ms,
        prefix_end_ms=prefix_end_ms,
        causal_diverge_ms=causal_diverge_ms,
        decisions=decision_log,
    )
    ep["decisions"] = decision_log
    ep["env_clock_history"] = env_clock_history
    ep["receipts"] = receipts_log
    return ep


def run_benchmark(
    tasks: list[TaskSpec],
    env: DesktopEnv,
    agent: LiveAgent,
    out_json: Path | None = None,
    realtime_pacing: bool | None = None,
    trailing_silence_ms: int | None = None,
    repeats: int = 1,
) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    audio_meta = build_audio_for_tasks(tasks, force=False)
    episodes: list[dict[str, Any]] = []
    for rep in range(repeats):
        for t in tasks:
            ep = run_task(
                t,
                env,
                agent,
                prefix_end_ms=audio_meta[t.id].get("prefix_end_ms"),
                causal_diverge_ms=audio_meta[t.id].get("causal_diverge_ms"),
                realtime_pacing=realtime_pacing,
                trailing_silence_ms=trailing_silence_ms,
            )
            ep["repeat_idx"] = rep
            episodes.append(ep)
    report = {
        "agent": getattr(agent, "name", agent.__class__.__name__),
        "summary": aggregate_report(episodes, repeats=repeats),
        "episodes": episodes,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
