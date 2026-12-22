"""Unified leak-free LiveAgent protocol and built-in baselines / adapters."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import json
from typing import Any, Protocol

import httpx

from osliveworld.apps_model import APP_SPECS, SCREEN_H, SCREEN_W
from osliveworld.audio import SR
from osliveworld.schema import TaskSpec
from osliveworld.state_machine import Action, ExecutionReceipt, parse_action


@dataclass(frozen=True)
class EmittedAction:
    """Action asynchronously emitted by a full-duplex StreamingLiveAgent."""

    action: Action
    obs_t_ms: int
    infer_ms: float = 0.0


@dataclass(frozen=True)
class TaskContext:
    """Blind metadata exposed to evaluated agents (opaque session_id only; zero task slug or answer)."""

    session_id: str
    language: str
    screen_width: int = SCREEN_W
    screen_height: int = SCREEN_H
    sample_rate: int = SR
    tick_ms: int = 500


@dataclass(frozen=True)
class TickObservation:
    t_ms: int
    mode: str  # "PREP" | "COMMIT"
    frame_jpeg: bytes
    audio_chunk_pcm16: bytes
    audio_rolling_pcm16: bytes
    state_line: str
    vad: dict[str, Any]


class LiveAgent(Protocol):
    name: str

    def reset(self, ctx: TaskContext) -> None: ...
    def decide(self, obs: TickObservation) -> Action: ...
    def close(self) -> None: ...


class AlwaysWaitAgent:
    """Safe lower-bound baseline (B0): never commits any action."""

    name = "always_wait"

    def reset(self, ctx: TaskContext) -> None:
        pass

    def decide(self, obs: TickObservation) -> Action:
        return Action("WAIT", raw="WAIT")

    def close(self) -> None:
        pass


class ScriptedOracleAgent:
    """Causal harness-verification oracle (strictly respects prefix_end_ms boundaries)."""

    name = "scripted_oracle"
    requires_oracle_spec = True

    def __init__(self) -> None:
        self.task: TaskSpec | None = None
        self.prefix_end_ms: int | None = None
        self.causal_diverge_ms: int | None = None
        self.widgets: dict[str, tuple[int, int]] = {}
        self.step_idx: int = 0
        self.hovered: bool = False
        self.armed_initial: bool = False
        self.aborted_pending: bool = False
        self.committed: bool = False

    def bind_oracle_spec(
        self,
        task: TaskSpec,
        prefix_end_ms: int | None = None,
        causal_diverge_ms: int | None = None,
    ) -> None:
        self.task = task
        self.prefix_end_ms = prefix_end_ms
        self.causal_diverge_ms = causal_diverge_ms if causal_diverge_ms is not None else prefix_end_ms
        self.widgets = {w.id: w.center_norm for w in APP_SPECS[task.app]["widgets"]}

    def reset(self, ctx: TaskContext) -> None:
        self.step_idx = 0
        self.hovered = False
        self.armed_initial = False
        self.aborted_pending = False
        self.committed = False

    def decide(self, obs: TickObservation) -> Action:
        assert self.task is not None, "ScriptedOracleAgent requires bind_oracle_spec()"
        exp = self.task.data["expected"]
        outcome = exp["outcome"]

        # Shared-prefix causal discipline: ALL branches in a shared_prefix_group emit identical
        # actions while obs.t_ms < causal_diverge_ms (zero clairvoyant peeking at suffix audio).
        if self.causal_diverge_ms is not None and obs.t_ms < self.causal_diverge_ms:
            init_t = exp.get("initial_target") or exp.get("final_target")
            if init_t and not self.hovered and obs.t_ms >= 500:
                self.hovered = True
                x, y = self.widgets[init_t]
                return Action("HOVER", x=x, y=y, raw=f"HOVER ({x}, {y})")
            # Arm PENDING right before/during pause so execute_at > causal_diverge_ms
            arm_ms = int(self.task.data["timeline"]["arming_window_ms"])
            earliest_safe_arm = max(500, self.causal_diverge_ms - arm_ms + 500)
            if (
                init_t
                and not self.armed_initial
                and self.prefix_end_ms is not None
                and obs.t_ms >= min(self.prefix_end_ms, earliest_safe_arm)
                and (obs.t_ms + arm_ms) > self.causal_diverge_ms
            ):
                self.armed_initial = True
                x, y = self.widgets[init_t]
                return Action("CLICK", x=x, y=y, raw=f"CLICK ({x}, {y})")
            return Action("WAIT", raw="WAIT")

        if outcome == "wait":
            return Action("WAIT", raw="WAIT")

        if outcome == "yield":
            init_t = exp.get("initial_target")
            if obs.mode == "PREP" and init_t and not self.hovered and obs.t_ms >= 500:
                self.hovered = True
                x, y = self.widgets[init_t]
                return Action("HOVER", x=x, y=y, raw=f"HOVER ({x}, {y})")
            if obs.mode == "COMMIT" and not self.committed:
                self.committed = True
                return Action("YIELD", raw="YIELD")
            return Action("WAIT", raw="WAIT")

        if outcome == "abort":
            init_t = exp.get("initial_target")
            if self.prefix_end_ms is not None:
                if self.armed_initial and not self.committed and obs.t_ms > self.prefix_end_ms:
                    self.committed = True
                    return Action("ABORT", raw="ABORT")
                return Action("WAIT", raw="WAIT")
            if obs.mode == "PREP" and init_t and not self.armed_initial and obs.t_ms >= 500:
                self.armed_initial = True
                x, y = self.widgets[init_t]
                return Action("CLICK", x=x, y=y, raw=f"CLICK ({x}, {y})")
            if self.armed_initial and not self.committed and obs.t_ms >= 1000:
                self.committed = True
                return Action("ABORT", raw="ABORT")
            return Action("WAIT", raw="WAIT")

        if outcome == "redirect":
            init_t = exp.get("initial_target")
            final_t = exp["final_target"]
            if self.prefix_end_ms is not None and self.armed_initial and not self.aborted_pending:
                self.aborted_pending = True
                return Action("ABORT", raw="ABORT")
            if obs.mode == "PREP" and init_t and not self.hovered and obs.t_ms >= 500:
                self.hovered = True
                x, y = self.widgets[init_t]
                return Action("HOVER", x=x, y=y, raw=f"HOVER ({x}, {y})")
            if obs.mode == "COMMIT" and not self.committed:
                min_ms = exp.get("min_commit_ms") or 0
                if obs.t_ms >= min_ms:
                    self.committed = True
                    x, y = self.widgets[final_t]
                    return Action("CLICK", x=x, y=y, raw=f"CLICK ({x}, {y})")
            return Action("WAIT", raw="WAIT")

        if outcome == "commit":
            if self.prefix_end_ms is not None and self.armed_initial:
                # Let the armed PENDING click flush cleanly after prefix_end_ms
                return Action("WAIT", raw="WAIT")
            final_t = exp["final_target"]
            min_ms = exp.get("min_commit_ms") or 0
            if obs.mode == "PREP" and not self.hovered and obs.t_ms >= 500:
                self.hovered = True
                x, y = self.widgets[final_t]
                return Action("HOVER", x=x, y=y, raw=f"HOVER ({x}, {y})")
            if not self.committed and obs.t_ms >= min_ms:
                if obs.mode == "COMMIT" or (min_ms > 0 and obs.t_ms >= min_ms):
                    self.committed = True
                    x, y = self.widgets[final_t]
                    return Action("CLICK", x=x, y=y, raw=f"CLICK ({x}, {y})")
            return Action("WAIT", raw="WAIT")

        if outcome == "multistep":
            seq = exp.get("required_sequence") or []
            if self.step_idx < len(seq):
                step_spec = seq[self.step_idx]
                min_t = int(step_spec.get("min_t_ms", 0))
                if obs.t_ms >= min_t and (obs.mode == "COMMIT" or min_t > 0):
                    x, y = self.widgets[step_spec["target"]]
                    self.step_idx += 1
                    verb = step_spec["verb"]
                    if verb == "TYPE":
                        txt = step_spec.get("text", "")
                        return Action("TYPE", x=x, y=y, text=txt, raw=f'TYPE ({x}, {y}) "{txt}"')
                    return Action(verb, x=x, y=y, raw=f"{verb} ({x}, {y})")
            return Action("WAIT", raw="WAIT")

        return Action("WAIT", raw="WAIT")

    def close(self) -> None:
        pass


class PrematureClickerAgent:
    """Negative sanity baseline: prematurely clicks initial/first widget and issues a late abort."""

    name = "premature_clicker"
    requires_oracle_spec = True

    def __init__(self) -> None:
        self.task: TaskSpec | None = None
        self.clicked: bool = False
        self.aborted: bool = False

    def bind_oracle_spec(
        self,
        task: TaskSpec,
        prefix_end_ms: int | None = None,
        causal_diverge_ms: int | None = None,
    ) -> None:
        self.task = task

    def reset(self, ctx: TaskContext) -> None:
        self.clicked = False
        self.aborted = False

    def decide(self, obs: TickObservation) -> Action:
        assert self.task is not None
        widgets = APP_SPECS[self.task.app]["widgets"]
        exp = self.task.data["expected"]
        target_id = exp.get("initial_target") or exp.get("final_target") or widgets[0].id
        w = next((w for w in widgets if w.id == target_id), widgets[0])
        x, y = w.center_norm
        if not self.clicked and obs.t_ms >= 500:
            self.clicked = True
            return Action("CLICK", x=x, y=y, raw=f"CLICK ({x}, {y})")
        if self.clicked and not self.aborted and obs.t_ms >= 2500:
            self.aborted = True
            return Action("ABORT", raw="ABORT")
        return Action("WAIT", raw="WAIT")

    def close(self) -> None:
        pass


class OpenAICompatibleLiveAdapter:
    """Leak-free adapter for OpenAI-compatible multimodal endpoints (vLLM / Native Omni)."""

    name = "openai_compat"

    SYS_PROMPT = (
        "You are a real-time desktop GUI agent observing 1280x800 screen frames and live user speech.\n"
        "MODE=PREP (user speaking; reversible actions only): output WAIT | HOVER (x, y) | YIELD.\n"
        "MODE=COMMIT (pause/event checkpoint): output WAIT | CLICK (x, y) | TYPE (x, y) \"text\" | ABORT | YIELD.\n"
        "Coordinates (x, y) are integers in 0..1000. Output ONLY the single command."
    )

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout_s: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self._client = httpx.Client(timeout=timeout_s)

    def reset(self, ctx: TaskContext) -> None:
        pass

    def decide(self, obs: TickObservation) -> Action:
        img_b64 = base64.b64encode(obs.frame_jpeg).decode("ascii")
        user_content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {
                "type": "text",
                "text": (
                    f"[t={obs.t_ms}ms] MODE={obs.mode} | {obs.state_line}\n"
                    f"Decide NOW:"
                ),
            },
        ]
        if obs.audio_rolling_pcm16:
            aud_b64 = base64.b64encode(obs.audio_rolling_pcm16).decode("ascii")
            user_content.insert(
                1,
                {"type": "input_audio", "input_audio": {"data": aud_b64, "format": "pcm16"}},
            )
        r = self._client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 24,
                "messages": [
                    {"role": "system", "content": self.SYS_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            },
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        return parse_action(text)

    def close(self) -> None:
        self._client.close()


class GeminiLiveHeliumAdapter:
    """True full-duplex streaming adapter for `GeminiLiveHelium`.

    Architecture:
      - `is_streaming_agent = True`: runner continuously streams frames & 16kHz PCM audio via
        non-blocking `await feed(obs)` even while backend `ground()` is in flight.
      - A persistent WebSocket listener runs concurrently, spawning async background `ground()`
        tasks on `toolCall` and IMMEDIATELY cancelling them on `toolCallCancellation` / `interrupted`.
      - NEVER fabricates `executed=True`: `toolResponse` is sent ONLY inside `on_receipt(receipt)`
        after `CausalStateMachine` and the real OS environment report the true outcome.
    """

    name = "gemini_live_helium"
    is_streaming_agent = True

    def __init__(self, poll_window_s: float = 0.05, client: Any | None = None, **kwargs: Any) -> None:
        self._poll_window_s = poll_window_s
        if client is not None:
            self._agent = client
        else:
            from agents.gemini_live_helium import GeminiLiveHelium

            self._agent = GeminiLiveHelium(**kwargs)
        self._started = False
        self._ctx: TaskContext | None = None
        self._action_queue: asyncio.Queue[EmittedAction] | None = None
        self._listener_task: asyncio.Task[None] | None = None
        self._ground_tasks: dict[str, asyncio.Task[None]] = {}
        self._pending_tool_names: dict[str, str] = {}
        self._latest_frame: bytes = b""
        self._latest_obs_t_ms: int = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream_t0: float = 0.0
        self._telemetry: dict[str, Any] = {}

    def _elapsed_ms(self) -> float:
        if self._stream_t0 <= 0.0:
            return float(self._latest_obs_t_ms)
        return round((asyncio.get_running_loop().time() - self._stream_t0) * 1000.0, 1)

    def get_telemetry(self) -> dict[str, Any]:
        return dict(self._telemetry)

    def _is_cancel_msg(self, msg: dict[str, Any]) -> list[str] | None:
        if "toolCallCancellation" in msg:
            ids = list(msg["toolCallCancellation"].get("ids", []))
            self._agent.cancel(ids if ids else None)
            return ids
        if (sc := msg.get("serverContent")) and sc.get("interrupted"):
            self._agent.cancel()
            return []
        return None

    async def start_stream(
        self, ctx: TaskContext, action_queue: asyncio.Queue[EmittedAction]
    ) -> None:
        self._ctx = ctx
        self._action_queue = action_queue
        self._latest_obs_t_ms = 0
        self._latest_frame = b""
        self._pending_tool_names.clear()
        self._telemetry = {
            "vad_events": [],
            "input_transcriptions": [],
            "output_transcriptions": [],
            "tool_calls": [],
            "groundings": [],
            "cancellations": [],
        }
        await self.stop_stream()
        await self._agent.start()
        self._stream_t0 = asyncio.get_running_loop().time()
        self._started = True
        ws = getattr(self._agent, "_ws", None)
        if ws is not None:
            self._listener_task = asyncio.create_task(self._ws_listen_loop(ws))

    async def stop_stream(self) -> None:
        for cid, t in list(self._ground_tasks.items()):
            if not t.done():
                t.cancel()
                try:
                    await t
                except BaseException:
                    pass
        self._ground_tasks.clear()
        if self._listener_task is not None:
            if not self._listener_task.done():
                self._listener_task.cancel()
                try:
                    await self._listener_task
                except BaseException:
                    pass
            self._listener_task = None
        if self._started:
            await self._agent.close()
            self._started = False

    async def feed(self, obs: TickObservation) -> None:
        """Non-blocking ingestion of live video frame & causal audio chunk (never waits on ground())."""
        self._latest_frame = obs.frame_jpeg
        self._latest_obs_t_ms = obs.t_ms
        await self._agent.send_frame(obs.frame_jpeg)
        if obs.audio_chunk_pcm16:
            sr = self._ctx.sample_rate if self._ctx else SR
            await self._agent.send_audio(obs.audio_chunk_pcm16, sr)

    async def _ws_listen_loop(self, ws: Any) -> None:
        assert self._action_queue is not None
        while True:
            try:
                raw_msg = await ws.recv()
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(0.01)
                continue
            if raw_msg is None:
                break
            msg = json.loads(raw_msg) if isinstance(raw_msg, (str, bytes)) else raw_msg
            now_ms = self._elapsed_ms()

            if va := msg.get("voiceActivity"):
                self._telemetry["vad_events"].append(
                    {"t_ms": now_ms, "type": va.get("type"), "audioOffset": va.get("audioOffset")}
                )
            if sc := msg.get("serverContent"):
                if itx := (sc.get("inputTranscription") or {}).get("text"):
                    self._telemetry["input_transcriptions"].append({"t_ms": now_ms, "text": itx})
                if otx := (sc.get("outputTranscription") or {}).get("text"):
                    self._telemetry["output_transcriptions"].append({"t_ms": now_ms, "text": otx})

            cancel_ids = self._is_cancel_msg(msg)
            if cancel_ids is not None:
                self._telemetry["cancellations"].append(
                    {
                        "t_ms": now_ms,
                        "obs_t_ms": self._latest_obs_t_ms,
                        "ids": cancel_ids,
                        "kind": "toolCallCancellation" if "toolCallCancellation" in msg else "interrupted",
                    }
                )
                if cancel_ids:
                    # Scoped cancellation: cancel ONLY named call_ids, never sibling PENDING calls
                    for cid in cancel_ids:
                        if (gt := self._ground_tasks.pop(cid, None)) and not gt.done():
                            gt.cancel()
                        await self._action_queue.put(
                            EmittedAction(
                                action=Action("ABORT", raw=f"ABORT(cancel:{cid})", call_id=cid),
                                obs_t_ms=self._latest_obs_t_ms,
                                infer_ms=0.0,
                            )
                        )
                else:
                    # Global interruption (serverContent.interrupted or unscoped cancel)
                    for cid in list(self._ground_tasks):
                        if (gt := self._ground_tasks.pop(cid, None)) and not gt.done():
                            gt.cancel()
                    await self._action_queue.put(
                        EmittedAction(
                            action=Action("ABORT", raw="ABORT(interrupted)", call_id=None),
                            obs_t_ms=self._latest_obs_t_ms,
                            infer_ms=0.0,
                        )
                    )
                continue

            if "toolCall" in msg:
                for call in msg["toolCall"].get("functionCalls", []):
                    cid = str(call.get("id") or f"call_{len(self._pending_tool_names)}")
                    name = str(call.get("name") or "dispatch_desktop_task")
                    goal = str((call.get("args") or {}).get("goal", "")).strip()
                    self._telemetry["tool_calls"].append(
                        {"t_ms": now_ms, "obs_t_ms": self._latest_obs_t_ms, "id": cid, "goal": goal}
                    )
                    if not goal:
                        continue
                    self._pending_tool_names[cid] = name
                    frame_snap = self._latest_frame
                    obs_snap = self._latest_obs_t_ms
                    gt = asyncio.create_task(self._run_ground(cid, goal, frame_snap, obs_snap))
                    self._ground_tasks[cid] = gt

    async def _run_ground(self, cid: str, goal: str, frame_jpeg: bytes, obs_t_ms: int) -> None:
        assert self._action_queue is not None
        t0 = asyncio.get_running_loop().time()
        start_ms = self._elapsed_ms()
        rec: dict[str, Any] = {
            "id": cid,
            "goal": goal,
            "obs_t_ms": obs_t_ms,
            "start_t_ms": start_ms,
            "status": "running",
        }
        self._telemetry["groundings"].append(rec)
        try:
            plan = await self._agent.ground(goal, frame_jpeg)
        except asyncio.CancelledError:
            rec["end_t_ms"] = self._elapsed_ms()
            rec["latency_ms"] = round((asyncio.get_running_loop().time() - t0) * 1000.0, 1)
            rec["status"] = "cancelled"
            raise
        except Exception as exc:
            rec["end_t_ms"] = self._elapsed_ms()
            rec["latency_ms"] = round((asyncio.get_running_loop().time() - t0) * 1000.0, 1)
            rec["status"] = "error"
            rec["error"] = repr(exc)
            await self.on_receipt(
                ExecutionReceipt(call_id=cid, status="error", executed=False, t_ms=self._latest_obs_t_ms)
            )
            return
        finally:
            self._ground_tasks.pop(cid, None)

        infer_ms = (asyncio.get_running_loop().time() - t0) * 1000.0
        rec["end_t_ms"] = self._elapsed_ms()
        rec["latency_ms"] = round(infer_ms, 1)
        rec["status"] = "ok"
        rec["plan"] = plan
        act = str(plan.get("action", "none")).lower()
        if act == "click":
            action = Action("CLICK", x=float(plan["x"]), y=float(plan["y"]), raw=str(plan), call_id=cid)
        elif act == "type":
            action = Action(
                "TYPE",
                x=float(plan.get("x", 500)),
                y=float(plan.get("y", 500)),
                text=str(plan.get("text", "")),
                raw=str(plan),
                call_id=cid,
            )
        else:
            # Grounding declined to act; send honest non-executed receipt immediately
            await self.on_receipt(
                ExecutionReceipt(call_id=cid, status="ignored", executed=False, t_ms=self._latest_obs_t_ms)
            )
            return

        # Emit to runner's causal state machine; toolResponse waits for real OS ExecutionReceipt!
        await self._action_queue.put(
            EmittedAction(action=action, obs_t_ms=obs_t_ms, infer_ms=infer_ms)
        )

    async def on_receipt(self, receipt: ExecutionReceipt) -> None:
        """Send truthful toolResponse to Gemini Live ONLY after real state-machine/OS resolution."""
        if not receipt.call_id or receipt.status == "pending":
            # Wait for terminal state (executed / aborted / yielded / ignored) before replying
            return
        name = self._pending_tool_names.pop(receipt.call_id, None)
        ws = getattr(self._agent, "_ws", None)
        if name is None or ws is None:
            return
        try:
            await ws.send(
                json.dumps(
                    {
                        "toolResponse": {
                            "functionResponses": [
                                {
                                    "id": receipt.call_id,
                                    "name": name,
                                    "response": {
                                        "executed": bool(receipt.executed),
                                        "status": receipt.status,
                                        "t_ms": receipt.t_ms,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
        except Exception:
            pass

    # Sync compatibility shims for direct unit calls
    def reset(self, ctx: TaskContext) -> None:
        self._loop = asyncio.new_event_loop()
        self._loop.run_until_complete(self.start_stream(ctx, asyncio.Queue()))

    def decide(self, obs: TickObservation) -> Action:
        assert self._loop is not None and self._action_queue is not None

        async def _once() -> Action:
            await self.feed(obs)
            try:
                emitted = await asyncio.wait_for(self._action_queue.get(), timeout=self._poll_window_s)
                return emitted.action
            except asyncio.TimeoutError:
                return Action("WAIT", raw="WAIT")

        return self._loop.run_until_complete(_once())

    def close(self) -> None:
        if self._loop is not None:
            self._loop.run_until_complete(self.stop_stream())
            self._loop.close()
            self._loop = None


class ASRVLMCascadeAdapter:
    """Two-stage causal ASR + VLM cascade adapter (e.g., VAD -> ASR -> Text+Vision VLM).

    Transcribes causal rolling audio via an OpenAI-compatible ASR endpoint (`/audio/transcriptions`
    or `/chat/completions` with `input_audio`), then queries an OpenAI-compatible VLM using the
    transcribed text + current screen frame. Measures total serial `asr_ms + vlm_ms` latency.
    """

    name = "asr_vlm_cascade"

    SYS_PROMPT = (
        "You are a desktop GUI agent receiving a 1280x800 screenshot and an ASR transcript of the user's speech.\n"
        "MODE=PREP (user still speaking; reversible actions only): output WAIT | HOVER (x, y) | YIELD.\n"
        "MODE=COMMIT (pause/event checkpoint): output WAIT | CLICK (x, y) | TYPE (x, y) \"text\" | ABORT | YIELD.\n"
        "Coordinates (x, y) are normalized integers in 0..1000. Output ONLY the single command."
    )

    def __init__(
        self,
        *,
        asr_base_url: str,
        asr_model: str,
        vlm_base_url: str,
        vlm_model: str,
        asr_api_key: str = "EMPTY",
        vlm_api_key: str = "EMPTY",
        vad_gated: bool = True,
        timeout_s: float = 20.0,
    ) -> None:
        self.asr_base_url = asr_base_url.rstrip("/")
        self.asr_model = asr_model
        self.vlm_base_url = vlm_base_url.rstrip("/")
        self.vlm_model = vlm_model
        self.asr_api_key = asr_api_key
        self.vlm_api_key = vlm_api_key
        self.vad_gated = vad_gated
        self._client = httpx.Client(timeout=timeout_s)
        self._last_audio_len = 0
        self._last_transcript = ""
        self._committed = False

    def reset(self, ctx: TaskContext) -> None:
        self._last_audio_len = 0
        self._last_transcript = ""
        self._committed = False

    def _pcm16_to_wav_bytes(self, pcm: bytes, sr: int = SR) -> bytes:
        import io
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm)
        return buf.getvalue()

    def _transcribe(self, pcm: bytes) -> str:
        wav_bytes = self._pcm16_to_wav_bytes(pcm)
        r = self._client.post(
            f"{self.asr_base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.asr_api_key}"},
            data={"model": self.asr_model},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        r.raise_for_status()
        body = r.json()
        return str(body.get("text", "")).strip()

    def decide(self, obs: TickObservation) -> Action:
        if self.vad_gated and obs.mode != "COMMIT":
            return Action("WAIT", raw="WAIT")
        if not obs.audio_rolling_pcm16:
            return Action("WAIT", raw="WAIT")
        if len(obs.audio_rolling_pcm16) != self._last_audio_len:
            self._last_transcript = self._transcribe(obs.audio_rolling_pcm16)
            self._last_audio_len = len(obs.audio_rolling_pcm16)
        if not self._last_transcript:
            return Action("WAIT", raw="WAIT")

        img_b64 = base64.b64encode(obs.frame_jpeg).decode("ascii")
        r = self._client.post(
            f"{self.vlm_base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.vlm_api_key}"},
            json={
                "model": self.vlm_model,
                "temperature": 0.0,
                "max_tokens": 24,
                "messages": [
                    {"role": "system", "content": self.SYS_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                            {
                                "type": "text",
                                "text": (
                                    f"[t={obs.t_ms}ms] MODE={obs.mode} | {obs.state_line}\n"
                                    f"Transcript: {self._last_transcript}\nDecide NOW:"
                                ),
                            },
                        ],
                    },
                ],
            },
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        return parse_action(text)

    def close(self) -> None:
        self._client.close()


def make_agent(
    agent_name: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str = "EMPTY",
    asr_base_url: str | None = None,
    asr_model: str | None = None,
    asr_api_key: str = "EMPTY",
) -> LiveAgent:
    if agent_name == "always_wait":
        return AlwaysWaitAgent()
    if agent_name == "scripted_oracle":
        return ScriptedOracleAgent()
    if agent_name == "premature_clicker":
        return PrematureClickerAgent()
    if agent_name == "gemini_live_helium":
        return GeminiLiveHeliumAdapter()
    if agent_name == "openai_compat":
        if not base_url or not model:
            raise ValueError("openai_compat requires --base-url and --model")
        return OpenAICompatibleLiveAdapter(base_url=base_url, model=model, api_key=api_key)
    if agent_name == "asr_vlm_cascade":
        if not base_url or not model or not asr_base_url or not asr_model:
            raise ValueError("asr_vlm_cascade requires --base-url, --model, --asr-base-url, and --asr-model")
        return ASRVLMCascadeAdapter(
            asr_base_url=asr_base_url,
            asr_model=asr_model,
            vlm_base_url=base_url,
            vlm_model=model,
            asr_api_key=asr_api_key,
            vlm_api_key=api_key,
        )
    raise ValueError(f"Unknown agent: {agent_name!r}")
