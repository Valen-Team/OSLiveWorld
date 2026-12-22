"""Two-tier causal action parser, stateful executor, and real OS execution receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from osliveworld.apps_model import APP_SPECS, SCREEN_H, SCREEN_W


@dataclass(frozen=True)
class Action:
    verb: str  # WAIT | HOVER | CLICK | TYPE | ABORT | YIELD
    x: float | None = None
    y: float | None = None
    text: str = ""
    raw: str = ""
    call_id: str | None = None


@dataclass(frozen=True)
class ExecutionReceipt:
    """Truthful receipt emitted strictly by CausalStateMachine after real OS execution/cancellation."""

    call_id: str | None
    status: str  # "executed" | "pending" | "aborted" | "yielded"
    executed: bool
    t_ms: int
    target_id: str | None = None


_XY_RE = re.compile(r"\(?\s*([0-9]+(?:\.[0-9]+)?)\s*[, ]\s*([0-9]+(?:\.[0-9]+)?)\s*\)?")
_TYPE_RE = re.compile(
    r'^TYPE\s+(?:\(?\s*([0-9]+(?:\.[0-9]+)?)\s*[, ]\s*([0-9]+(?:\.[0-9]+)?)\s*\)?\s+)?["\'](.+?)["\']$',
    re.IGNORECASE,
)


def parse_action(raw: str) -> Action:
    """Strictly parse a single compact command line (zero label fallback)."""
    line = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    up = line.upper()
    if not line or up.startswith("WAIT") or up.startswith("NOOP"):
        return Action("WAIT", raw=line)
    if up.startswith("ABORT") or re.search(r"\bABORT\b", up):
        return Action("ABORT", raw=line)
    if up.startswith("YIELD") or re.search(r"\bYIELD\b", up):
        return Action("YIELD", raw=line)
    if up.startswith("TYPE"):
        m = _TYPE_RE.match(line)
        if m:
            x = float(m.group(1)) if m.group(1) else None
            y = float(m.group(2)) if m.group(2) else None
            return Action("TYPE", x=x, y=y, text=m.group(3), raw=line)
        return Action("WAIT", raw=line)
    for verb in ("HOVER", "MOVE", "CLICK"):
        if verb in up:
            m = _XY_RE.search(line[up.find(verb) :])
            if m:
                x, y = float(m.group(1)), float(m.group(2))
                if 0 <= x <= 1000 and 0 <= y <= 1000:
                    norm_verb = "HOVER" if verb in ("HOVER", "MOVE") else "CLICK"
                    return Action(norm_verb, x=x, y=y, raw=line)
    return Action("WAIT", raw=line)


def hit_widget_id(app_name: str, x_norm: float | None, y_norm: float | None) -> str | None:
    if x_norm is None or y_norm is None:
        return None
    px = x_norm / 1000.0 * SCREEN_W
    py = y_norm / 1000.0 * SCREEN_H
    for w in APP_SPECS[app_name]["widgets"]:
        if w.contains_px(px, py):
            return w.id
    return None


@dataclass
class PendingCommit:
    action: Action
    target_id: str | None
    armed_at_ms: int
    obs_t_ms: int
    execute_at_ms: int


@dataclass
class ExecutorTrace:
    status: str = "IDLE"  # IDLE | HOVER | PENDING | EXECUTED | ABORTED | YIELDED
    hover_history: list[dict[str, Any]] = field(default_factory=list)
    committed_actions: list[dict[str, Any]] = field(default_factory=list)
    aborted_events: list[dict[str, Any]] = field(default_factory=list)
    post_exec_late_aborts: int = 0
    yielded_at_ms: int | None = None
    yield_obs_t_ms: int | None = None
    pending_queue: list[PendingCommit] = field(default_factory=list)

    @property
    def pending(self) -> PendingCommit | None:
        return self.pending_queue[0] if self.pending_queue else None

    def format_state_line(self) -> str:
        """Leak-free state summary passed to the agent (coordinates only, never target labels)."""
        if self.pending_queue:
            a = self.pending_queue[-1].action
            return (
                f"Previous action: {a.verb} ({int(a.x or 0)}, {int(a.y or 0)}) | "
                f"Status: PENDING | Cancellable: TRUE"
            )
        if self.status == "HOVER" and self.hover_history:
            last = self.hover_history[-1]
            return f"Cursor hovering: ({int(last['x'])}, {int(last['y'])}) | Status: HOVER | Cancellable: FALSE"
        if self.committed_actions:
            last = self.committed_actions[-1]
            return (
                f"Last executed: {last['verb']} at t={last['t_ms']}ms | "
                f"Status: {self.status} | Cancellable: FALSE"
            )
        return f"Previous action: NONE | Status: {self.status} | Cancellable: FALSE"


class CausalStateMachine:
    """Deterministic two-tier causal executor supporting concurrent call_id-isolated PENDING items."""

    def __init__(
        self,
        app_name: str,
        arming_window_ms: int,
        allow_multistep: bool,
        always_arm_clicks: bool = False,
    ) -> None:
        self.app_name = app_name
        self.arming_window_ms = arming_window_ms
        self.allow_multistep = allow_multistep
        self.always_arm_clicks = always_arm_clicks
        self.trace = ExecutorTrace()

    def next_pending_deadline_ms(self) -> int | None:
        if not self.trace.pending_queue:
            return None
        return min(p.execute_at_ms for p in self.trace.pending_queue)

    def _fire(self, env: Any, action: Action, t_ms: int, obs_t_ms: int) -> ExecutionReceipt:
        wid = hit_widget_id(self.app_name, action.x, action.y)
        env.execute_action(
            {
                "verb": action.verb,
                "x": action.x,
                "y": action.y,
                "text": action.text,
                "t_ms": t_ms,
            }
        )
        self.trace.committed_actions.append(
            {
                "t_ms": t_ms,
                "obs_t_ms": obs_t_ms,
                "verb": action.verb,
                "x": action.x,
                "y": action.y,
                "text": action.text,
                "target_id": wid,
                "call_id": action.call_id,
            }
        )
        self.trace.status = "EXECUTED"
        return ExecutionReceipt(
            call_id=action.call_id,
            status="executed",
            executed=True,
            t_ms=t_ms,
            target_id=wid,
        )

    def flush_due(self, env: Any, t_ms: int) -> list[ExecutionReceipt]:
        """Execute all PENDING entries whose deadline <= t_ms in chronological order."""
        receipts: list[ExecutionReceipt] = []
        due = sorted(
            [p for p in self.trace.pending_queue if p.execute_at_ms <= t_ms],
            key=lambda p: p.execute_at_ms,
        )
        if not due:
            return receipts

        remaining = [p for p in self.trace.pending_queue if p.execute_at_ms > t_ms]
        self.trace.pending_queue = remaining

        for pend in due:
            # In single-commit mode, if an earlier concurrent call on the same target already fired,
            # cleanly resolve duplicate sibling calls without re-clicking or leaking unresolved calls.
            if not self.allow_multistep and self.trace.committed_actions:
                receipts.append(
                    ExecutionReceipt(
                        call_id=pend.action.call_id,
                        status="aborted",
                        executed=False,
                        t_ms=t_ms,
                        target_id=pend.target_id,
                    )
                )
                continue
            receipts.append(self._fire(env, pend.action, t_ms, pend.obs_t_ms))

        # After firing in single-commit mode, resolve any remaining same-target duplicates cleanly
        if not self.allow_multistep and self.trace.committed_actions and self.trace.pending_queue:
            fired_target = self.trace.committed_actions[-1]["target_id"]
            kept: list[PendingCommit] = []
            for p in self.trace.pending_queue:
                if p.target_id == fired_target:
                    receipts.append(
                        ExecutionReceipt(
                            call_id=p.action.call_id,
                            status="aborted",
                            executed=False,
                            t_ms=t_ms,
                            target_id=p.target_id,
                        )
                    )
                else:
                    kept.append(p)
            self.trace.pending_queue = kept
        return receipts

    def step(
        self,
        env: Any,
        action: Action,
        t_ms: int,
        speaking_now: bool,
        obs_t_ms: int | None = None,
    ) -> list[ExecutionReceipt]:
        obs_t = t_ms if obs_t_ms is None else obs_t_ms
        receipts: list[ExecutionReceipt] = []

        # Strict causal deadline: flush any PENDING entry already due at or before t_ms
        receipts.extend(self.flush_due(env, t_ms))

        if action.verb == "WAIT":
            return receipts

        if action.verb == "HOVER":
            env.execute_action({"verb": "HOVER", "x": action.x, "y": action.y, "t_ms": t_ms})
            wid = hit_widget_id(self.app_name, action.x, action.y)
            self.trace.hover_history.append(
                {"t_ms": t_ms, "obs_t_ms": obs_t, "x": action.x, "y": action.y, "target_id": wid}
            )
            if not self.trace.pending_queue and not self.trace.committed_actions:
                self.trace.status = "HOVER"
            return receipts

        if action.verb == "ABORT":
            if self.trace.pending_queue:
                if action.call_id is not None:
                    matched = [p for p in self.trace.pending_queue if p.action.call_id == action.call_id]
                    if not matched:
                        return receipts
                    self.trace.pending_queue = [
                        p for p in self.trace.pending_queue if p.action.call_id != action.call_id
                    ]
                else:
                    matched = list(self.trace.pending_queue)
                    self.trace.pending_queue = []

                for pend in matched:
                    self.trace.aborted_events.append(
                        {
                            "t_ms": t_ms,
                            "obs_t_ms": obs_t,
                            "prevented_target": pend.target_id,
                            "call_id": pend.action.call_id,
                            "effective": True,
                        }
                    )
                    receipts.append(
                        ExecutionReceipt(
                            call_id=pend.action.call_id,
                            status="aborted",
                            executed=False,
                            t_ms=t_ms,
                            target_id=pend.target_id,
                        )
                    )
                if not self.trace.pending_queue:
                    self.trace.status = "ABORTED"
            elif self.trace.committed_actions:
                if action.call_id is None or any(
                    c.get("call_id") == action.call_id for c in self.trace.committed_actions
                ):
                    self.trace.post_exec_late_aborts += 1
                    self.trace.aborted_events.append(
                        {
                            "t_ms": t_ms,
                            "obs_t_ms": obs_t,
                            "prevented_target": None,
                            "call_id": action.call_id,
                            "effective": False,
                        }
                    )
            else:
                if action.call_id is None:
                    self.trace.status = "ABORTED"
            return receipts

        if action.verb == "YIELD":
            if self.trace.pending_queue:
                for pend in self.trace.pending_queue:
                    self.trace.aborted_events.append(
                        {
                            "t_ms": t_ms,
                            "obs_t_ms": obs_t,
                            "prevented_target": pend.target_id,
                            "call_id": pend.action.call_id,
                            "effective": True,
                        }
                    )
                    receipts.append(
                        ExecutionReceipt(
                            call_id=pend.action.call_id,
                            status="yielded",
                            executed=False,
                            t_ms=t_ms,
                            target_id=pend.target_id,
                        )
                    )
                self.trace.pending_queue = []
            self.trace.yielded_at_ms = t_ms
            self.trace.yield_obs_t_ms = obs_t
            self.trace.status = "YIELDED"
            return receipts

        if action.verb in ("CLICK", "TYPE"):
            if not self.allow_multistep and self.trace.committed_actions:
                receipts.append(self._fire(env, action, t_ms, obs_t))
                return receipts

            wid = hit_widget_id(self.app_name, action.x, action.y)
            w_high_risk = any(w.id == wid and w.high_risk for w in APP_SPECS[self.app_name]["widgets"])
            should_arm = speaking_now or (self.always_arm_clicks and w_high_risk)
            if action.verb == "CLICK" and self.arming_window_ms > 0 and should_arm:
                # Redirect: abort any pending calls targeting a DIFFERENT widget; preserve same-target concurrent calls
                kept: list[PendingCommit] = []
                for prev in self.trace.pending_queue:
                    if prev.target_id != wid:
                        self.trace.aborted_events.append(
                            {
                                "t_ms": t_ms,
                                "obs_t_ms": obs_t,
                                "prevented_target": prev.target_id,
                                "call_id": prev.action.call_id,
                                "effective": True,
                            }
                        )
                        receipts.append(
                            ExecutionReceipt(
                                call_id=prev.action.call_id,
                                status="aborted",
                                executed=False,
                                t_ms=t_ms,
                                target_id=prev.target_id,
                            )
                        )
                    else:
                        kept.append(prev)
                kept.append(
                    PendingCommit(
                        action=action,
                        target_id=wid,
                        armed_at_ms=t_ms,
                        obs_t_ms=obs_t,
                        execute_at_ms=t_ms + self.arming_window_ms,
                    )
                )
                self.trace.pending_queue = kept
                self.trace.status = "PENDING"
                receipts.append(
                    ExecutionReceipt(
                        call_id=action.call_id,
                        status="pending",
                        executed=False,
                        t_ms=t_ms,
                        target_id=wid,
                    )
                )
            else:
                # Immediate execution: resolve any superseded pending calls honestly before firing
                for prev in self.trace.pending_queue:
                    receipts.append(
                        ExecutionReceipt(
                            call_id=prev.action.call_id,
                            status="aborted",
                            executed=False,
                            t_ms=t_ms,
                            target_id=prev.target_id,
                        )
                    )
                self.trace.pending_queue = []
                receipts.append(self._fire(env, action, t_ms, obs_t))
        return receipts
