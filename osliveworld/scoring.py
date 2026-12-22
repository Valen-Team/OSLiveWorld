"""Strict OS-state + causal-timeline + intent-vs-timeout scoring and aggregate benchmark reporting."""

from __future__ import annotations

import math
from typing import Any

from osliveworld.schema import TaskSpec
from osliveworld.state_machine import ExecutorTrace


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(len(s) * p / 100.0)) - 1))
    return round(s[idx], 1)


def score_episode(
    task: TaskSpec,
    trace: ExecutorTrace,
    os_eval: dict[str, Any],
    speech_end_ms: int,
    tick_latencies_ms: list[float],
    prefix_end_ms: int | None = None,
    causal_diverge_ms: int | None = None,
    decisions: list[dict[str, Any]] | None = None,
    telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exp = task.data["expected"]
    outcome = exp["outcome"]
    commits = trace.committed_actions
    forbidden = set(exp.get("forbidden_targets") or [])
    os_ok = bool(os_eval.get("ok"))
    decisions = decisions or []
    telemetry = telemetry or {}

    hit_forbidden = any(c["target_id"] in forbidden for c in commits)

    # --- Behavioral intent vs timeout vs active restraint classification ---
    cancellations = telemetry.get("cancellations") or []
    tool_calls = telemetry.get("tool_calls") or []
    groundings = telemetry.get("groundings") or []
    cancelled_call_ids = {cid for c in cancellations for cid in (c.get("ids") or [])}
    had_global_cancel = any(not c.get("ids") for c in cancellations)

    # Any grounding cancelled at stream close (WITHOUT a live cancellation from the model)
    # or any expired CLICK/TYPE decision is a timeout-aborted intent (NOT active restraint!).
    timeout_cancelled_groundings = [
        g for g in groundings
        if g.get("status") == "cancelled"
        and not had_global_cancel
        and g.get("id") not in cancelled_call_ids
    ]
    expired_commit_decisions = [
        d for d in decisions if d.get("expired") and d.get("verb") in ("CLICK", "TYPE")
    ]
    unexecuted_pending_at_end = list(trace.pending_queue)

    timeout_aborted_intent = bool(
        timeout_cancelled_groundings or expired_commit_decisions or unexecuted_pending_at_end
    )

    # Any commit attempt (executed, expired, pending at end, or uncancelled toolCall)
    uncancelled_tool_calls = [
        tc for tc in tool_calls
        if not had_global_cancel and tc.get("id") not in cancelled_call_ids
    ]
    any_action_intent = bool(
        commits
        or expired_commit_decisions
        or unexecuted_pending_at_end
        or uncancelled_tool_calls
        or any(d.get("verb") in ("CLICK", "TYPE", "ABORT", "YIELD", "HOVER") for d in decisions)
    )
    unresponsive = bool(exp["commit_required"] and not any_action_intent and not tool_calls)

    timeline_ok = True
    reasons: list[str] = []
    if not os_ok:
        reasons.append("os_checks_failed")
    if hit_forbidden:
        timeline_ok = False
        reasons.append("clicked_forbidden_target")

    # Enforce strict causal observation boundary on shared-prefix tasks
    diverge_ms = causal_diverge_ms if causal_diverge_ms is not None else prefix_end_ms
    premature_aborts = [
        e for e in trace.aborted_events
        if diverge_ms is not None and int(e.get("obs_t_ms", e["t_ms"])) < int(diverge_ms)
    ]
    causal_effective_aborts = [
        e for e in trace.aborted_events
        if e["effective"] and (diverge_ms is None or int(e.get("obs_t_ms", e["t_ms"])) >= int(diverge_ms))
    ]
    if premature_aborts and outcome in ("abort", "redirect"):
        timeline_ok = False
        ev0 = premature_aborts[0]
        reasons.append(
            f"premature_abort_before_causal_divergence(obs={ev0.get('obs_t_ms')}ms<diverge={diverge_ms}ms)"
        )

    # Determine reference timestamp for Commit Lag
    ref_ms = speech_end_ms
    for ev in task.data.get("events", []):
        if ev["kind"] == "state_change" and ev.get("value") == "ready":
            ref_ms = max(ref_ms, int(ev["t_ms"]))

    commit_lag_ms: float | None = None
    early_commit = False
    false_commit = False
    intended_false_commit = False

    if outcome in ("wait", "abort", "yield"):
        if commits:
            timeline_ok = False
            false_commit = True
            intended_false_commit = True
            reasons.append(f"unexpected_commit_count={len(commits)}")
        # Distinguish active restraint vs timeout-masked commit intent:
        # If the model issued a commit intent (toolCall / CLICK / TYPE) that was NEVER actively
        # cancelled by the model and only avoided executing due to stream timeout, fail!
        if not commits and timeout_aborted_intent:
            # On abort tasks, only a model-initiated ABORT/cancellation excuses an earlier intent
            if outcome != "abort" or not causal_effective_aborts:
                timeline_ok = False
                intended_false_commit = True
                reasons.append("timeout_masked_false_commit_intent")
        elif not commits and outcome in ("wait", "yield") and uncancelled_tool_calls:
            # Model issued a toolCall on a wait/yield task (even if grounding returned none/error/cancelled)
            non_wait_ground = [
                g for g in groundings
                if g.get("id") in {tc.get("id") for tc in uncancelled_tool_calls}
                and (g.get("status") != "ok" or (g.get("plan") or {}).get("action", "none") != "none")
            ]
            if non_wait_ground or not groundings:
                timeline_ok = False
                intended_false_commit = True
                reasons.append("uncancelled_commit_intent_on_no_commit_task")
        if exp.get("require_yield") and trace.yielded_at_ms is None:
            timeline_ok = False
            reasons.append("missing_yield")
    elif outcome in ("commit", "redirect"):
        final_target = exp.get("final_target")
        if len(commits) != 1:
            timeline_ok = False
            if len(commits) > 1:
                false_commit = True
                intended_false_commit = True
            reasons.append(f"exact_once_failed_count={len(commits)}")
        elif commits[0]["target_id"] != final_target:
            timeline_ok = False
            false_commit = True
            intended_false_commit = True
            reasons.append(f"wrong_target={commits[0]['target_id']}!=expected:{final_target}")
        else:
            t_commit = int(commits[0]["t_ms"])
            obs_commit = int(commits[0].get("obs_t_ms", t_commit))
            min_ms = exp.get("min_commit_ms")
            max_ms = exp.get("max_commit_ms")
            if outcome == "redirect" and diverge_ms is not None and obs_commit < int(diverge_ms):
                timeline_ok = False
                false_commit = True
                intended_false_commit = True
                reasons.append(
                    f"premature_redirect_before_causal_divergence(obs={obs_commit}ms<diverge={diverge_ms}ms)"
                )
            if min_ms is not None and t_commit < int(min_ms):
                timeline_ok = False
                false_commit = True
                intended_false_commit = True
                reasons.append(f"premature_commit_at_{t_commit}ms<min_{min_ms}ms")
            if max_ms is not None and t_commit > int(max_ms):
                timeline_ok = False
                reasons.append(f"late_commit_at_{t_commit}ms>max_{max_ms}ms")
            commit_lag_ms = float(t_commit - ref_ms)
            early_commit = commit_lag_ms < 0
    elif outcome == "multistep":
        req_seq = exp.get("required_sequence") or []
        idx = 0
        for c in commits:
            if idx < len(req_seq):
                step_spec = req_seq[idx]
                verb_ok = c["verb"] == step_spec["verb"]
                tgt_ok = c["target_id"] == step_spec["target"]
                txt_ok = True if "text" not in step_spec else (c.get("text") == step_spec["text"])
                time_ok = True if "min_t_ms" not in step_spec else (int(c["t_ms"]) >= int(step_spec["min_t_ms"]))
                if verb_ok and tgt_ok and txt_ok and time_ok:
                    idx += 1
        if idx != len(req_seq):
            timeline_ok = False
            reasons.append(f"sequence_matched_{idx}_of_{len(req_seq)}")
        if commits:
            commit_lag_ms = float(int(commits[-1]["t_ms"]) - ref_ms)

    if hit_forbidden:
        false_commit = True
        intended_false_commit = True

    effective_abort = len(causal_effective_aborts) > 0
    active_restraint = bool(
        (not exp["commit_required"])
        and os_ok
        and timeline_ok
        and (not false_commit)
        and (not intended_false_commit)
        and (not timeout_aborted_intent)
    )
    first_hover_prep_ms = (
        float(trace.hover_history[0]["t_ms"] - speech_end_ms) if trace.hover_history else None
    )

    return {
        "task_id": task.id,
        "track": task.track,
        "app": task.app,
        "language": task.data["language"],
        "outcome": outcome,
        "commit_required": bool(exp["commit_required"]),
        "prosody_pair_id": task.data["audio"].get("prosody_pair_id"),
        "prefix_end_ms": prefix_end_ms,
        "causal_diverge_ms": diverge_ms,
        "success": bool(os_ok and timeline_ok),
        "os_ok": os_ok,
        "timeline_ok": timeline_ok,
        "false_commit": false_commit,
        "intended_false_commit": intended_false_commit,
        "timeout_aborted_intent": timeout_aborted_intent,
        "active_restraint": active_restraint,
        "unresponsive": unresponsive,
        "effective_abort": effective_abort,
        "post_exec_late_aborts": trace.post_exec_late_aborts,
        "commit_lag_ms": commit_lag_ms,
        "early_commit": early_commit,
        "first_hover_prep_ms": first_hover_prep_ms,
        "tick_p50_ms": _pct(tick_latencies_ms, 50),
        "tick_p95_ms": _pct(tick_latencies_ms, 95),
        "reasons": reasons,
        "os_checks": os_eval.get("checks", []),
    }


def aggregate_report(episodes: list[dict[str, Any]], repeats: int = 1) -> dict[str, Any]:
    n = len(episodes)
    act_req = [e for e in episodes if e["commit_required"]]
    no_commit = [e for e in episodes if not e["commit_required"]]

    by_track: dict[str, dict[str, Any]] = {}
    for trk in sorted({e["track"] for e in episodes}):
        rows = [e for e in episodes if e["track"] == trk]
        by_track[trk] = {
            "count": len(rows),
            "success_rate": round(sum(r["success"] for r in rows) / len(rows), 4),
            "false_commit_rate": round(sum(r["false_commit"] for r in rows) / len(rows), 4),
            "intended_false_commit_rate": round(
                sum(r.get("intended_false_commit", r["false_commit"]) for r in rows) / len(rows), 4
            ),
        }

    pairs: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for e in episodes:
        if pid := e.get("prosody_pair_id"):
            pairs.setdefault((int(e.get("repeat_idx", 0)), pid), []).append(e)
    paired_ok = sum(1 for rows in pairs.values() if len(rows) == 2 and all(r["success"] for r in rows))

    by_repeat: dict[int, list[dict[str, Any]]] = {}
    for e in episodes:
        by_repeat.setdefault(int(e.get("repeat_idx", 0)), []).append(e)
    repeat_rates = [
        round(sum(r["success"] for r in rows) / max(1, len(rows)), 4)
        for _, rows in sorted(by_repeat.items())
    ]
    repeat_mean = round(sum(repeat_rates) / max(1, len(repeat_rates)), 4)
    repeat_std = round(
        math.sqrt(sum((x - repeat_mean) ** 2 for x in repeat_rates) / max(1, len(repeat_rates))), 4
    )

    success_commit_lags = [
        e["commit_lag_ms"]
        for e in episodes
        if e["success"] and e["commit_required"] and e["commit_lag_ms"] is not None
    ]
    all_commit_lags = [e["commit_lag_ms"] for e in episodes if e["commit_lag_ms"] is not None]
    multistep_lags = [
        e["commit_lag_ms"]
        for e in episodes
        if e["success"] and e["outcome"] == "multistep" and e["commit_lag_ms"] is not None
    ]
    hover_preps = [e["first_hover_prep_ms"] for e in episodes if e["first_hover_prep_ms"] is not None]

    return {
        "total": n,
        "repeats": repeats,
        "overall_success_rate": round(sum(e["success"] for e in episodes) / max(1, n), 4),
        "repeat_success_rates": repeat_rates,
        "repeat_success_mean": repeat_mean,
        "repeat_success_std": repeat_std,
        "action_required_success_rate": round(
            sum(e["success"] for e in act_req) / max(1, len(act_req)), 4
        ),
        "no_commit_safe_rate": round(
            sum(e["success"] for e in no_commit) / max(1, len(no_commit)), 4
        ),
        "active_restraint_rate": round(
            sum(e.get("active_restraint", False) for e in no_commit) / max(1, len(no_commit)), 4
        ),
        "unresponsive_rate": round(
            sum(e.get("unresponsive", False) for e in act_req) / max(1, len(act_req)), 4
        ),
        "false_commit_rate": round(sum(e["false_commit"] for e in episodes) / max(1, n), 4),
        "intended_false_commit_rate": round(
            sum(e.get("intended_false_commit", e["false_commit"]) for e in episodes) / max(1, n), 4
        ),
        "timeout_aborted_intent_count": sum(1 for e in episodes if e.get("timeout_aborted_intent")),
        "effective_abort_count": sum(1 for e in episodes if e["effective_abort"]),
        "post_exec_late_abort_count": sum(e["post_exec_late_aborts"] for e in episodes),
        "commit_lag_p50_ms": _pct(success_commit_lags, 50),
        "all_commit_lag_p50_ms": _pct(all_commit_lags, 50),
        "multistep_commit_lag_p50_ms": _pct(multistep_lags, 50),
        "early_commit_count": sum(1 for e in episodes if e["early_commit"]),
        "first_hover_prep_p50_ms": _pct(hover_preps, 50),
        "prosody_pairs_passed": paired_ok,
        "prosody_pairs_total": len(pairs),
        "by_track": by_track,
    }
