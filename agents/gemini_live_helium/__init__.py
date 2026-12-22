"""Minimal Frontend (Gemini Live) + Backend (Gemini Helium) interface for benchmark tasks."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import httpx
import websockets

GEMINI_ORIGIN = "https://generativelanguage.googleapis.com"
GEMINI_LIVE_WS = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)


def load_api_key() -> str:
    if key := os.environ.get("GEMINI_API_KEY", "").strip():
        return key
    paths = [
        Path(os.environ["GEMINI_CREDENTIALS_FILE"]).expanduser()
        if os.environ.get("GEMINI_CREDENTIALS_FILE")
        else None,
        Path.cwd() / ".credentials" / "gemini-api.json",
        Path(__file__).resolve().parents[2] / ".credentials" / "gemini-api.json",
    ]
    for p in paths:
        if p and p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if key := str(data.get("api_key") or data.get("GEMINI_API_KEY") or "").strip():
                return key
    raise RuntimeError("Set GEMINI_API_KEY or GEMINI_CREDENTIALS_FILE")


def _extract_json(text: str) -> dict[str, Any]:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.DOTALL).strip()
    i, j = s.find("{"), s.rfind("}")
    return json.loads(s[i : j + 1] if i >= 0 and j > i else s)


class GeminiLiveHelium:
    """Minimal 2-tier agent: Gemini Live (front) delegates GUI grounding to Gemini Helium (back)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        live_model: str = "gemini-live-1",
        backend_model: str = "gemini-helium",
        thinking_level: str = "MINIMAL",
    ) -> None:
        self.api_key = api_key or load_api_key()
        self.live_model = live_model
        self.backend_model = backend_model
        self.thinking_level = thinking_level
        self._http: httpx.AsyncClient | None = None
        self._ws: Any = None
        self._frame: bytes | None = None
        self._in_flight: dict[str, asyncio.Task[Any]] = {}

    async def __aenter__(self) -> GeminiLiveHelium:
        await self.start()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def start(self) -> None:
        self._http = httpx.AsyncClient(timeout=30.0)
        headers = {"x-goog-api-key": self.api_key}

        async def _connect_ws() -> None:
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    self._ws = await websockets.connect(
                        GEMINI_LIVE_WS, additional_headers=headers, max_size=16 * 1024 * 1024, open_timeout=20
                    )
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.5 * (attempt + 1))
            assert self._ws is not None or last_err is None
            await self._ws.send(json.dumps({
                "setup": {
                    "model": f"models/{self.live_model}",
                    "generationConfig": {"responseModalities": ["AUDIO"]},
                    "outputAudioTranscription": {},
                    "systemInstruction": {"parts": [{"text": (
                        "Real-time desktop assistant. Reply briefly. For any UI action, call "
                        "dispatch_desktop_task(goal). Never claim success unless toolResponse "
                        "has executed=true; if status='needs_approval', ask the user."
                    )}]},
                    "tools": [{"functionDeclarations": [{
                        "name": "dispatch_desktop_task",
                        "description": "Delegate a desktop UI step to the vision backend.",
                        "parameters": {
                            "type": "OBJECT",
                            "required": ["goal"],
                            "properties": {"goal": {"type": "STRING"}},
                        },
                    }]}],
                }
            }))
            while "setupComplete" not in json.loads(await asyncio.wait_for(self._ws.recv(), 20)):
                pass

        async def _warmup_http() -> None:
            for attempt in range(3):
                try:
                    await self._http.get(f"{GEMINI_ORIGIN}/v1beta/models", headers=headers)
                    return
                except Exception:
                    if attempt < 2:
                        await asyncio.sleep(0.4 * (attempt + 1))

        await asyncio.gather(
            _warmup_http(),
            _connect_ws(),
        )

    async def close(self) -> None:
        self.cancel()
        if self._ws:
            await self._ws.close()
        if self._http:
            await self._http.aclose()

    def cancel(self, call_ids: list[str] | None = None) -> list[str]:
        ids = list(self._in_flight) if call_ids is None else call_ids
        cancelled = []
        for cid in ids:
            if (t := self._in_flight.pop(cid, None)) and not t.done():
                t.cancel()
                cancelled.append(cid)
        return cancelled

    async def send_frame(self, jpeg_bytes: bytes) -> None:
        self._frame = jpeg_bytes
        await self._ws.send(json.dumps({
            "realtimeInput": {"video": {"mimeType": "image/jpeg", "data": base64.b64encode(jpeg_bytes).decode()}}
        }))

    async def send_audio(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> None:
        await self._ws.send(json.dumps({
            "realtimeInput": {"audio": {
                "mimeType": f"audio/pcm;rate={sample_rate}",
                "data": base64.b64encode(pcm16_bytes).decode(),
            }}
        }))

    async def ground(self, goal: str, jpeg_bytes: bytes | None = None) -> dict[str, Any]:
        frame = jpeg_bytes or self._frame
        if not frame:
            raise RuntimeError("No frame available")
        t0 = time.perf_counter()
        resp = await self._http.post(
            f"{GEMINI_ORIGIN}/v1beta/models/{self.backend_model}:generateContent",
            headers={"x-goog-api-key": self.api_key, "content-type": "application/json"},
            json={
                "systemInstruction": {"parts": [{"text": (
                    'Return ONLY JSON: {"action":"click"|"type"|"none","x":0..1000,"y":0..1000,'
                    '"text":"","risk":"low"|"high","reason":""}. Mark send/delete/pay as risk="high".'
                )}]},
                "contents": [{"role": "user", "parts": [
                    {"text": f"Goal: {goal}"},
                    {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(frame).decode()}},
                ]}],
                "generationConfig": {
                    "temperature": 0,
                    "responseMimeType": "application/json",
                    "thinkingConfig": {"thinkingLevel": self.thinking_level},
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"] if not p.get("thought"))
        plan = _extract_json(text)
        plan["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return plan

    async def step(
        self,
        text: str,
        *,
        on_action: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
        timeout_s: float = 25.0,
    ) -> dict[str, Any]:
        """Send a user instruction, run backend grounding via on_action, return transcript & actions."""
        t0 = time.perf_counter()
        await self._ws.send(json.dumps({
            "clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True}
        }))
        transcript, actions, pending = [], [], set()
        last_tool_ms, audio_bytes = None, 0

        async def _run(cid: str, name: str, goal: str) -> None:
            nonlocal last_tool_ms
            try:
                plan = await self.ground(goal)
                outcome = await on_action(plan)
                actions.append({"goal": goal, "plan": plan, "outcome": outcome})
                await self._ws.send(json.dumps({
                    "toolResponse": {"functionResponses": [{"id": cid, "name": name, "response": outcome}]}
                }))
                last_tool_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                pending.discard(cid)

        while True:
            msg = json.loads(await asyncio.wait_for(self._ws.recv(), timeout_s))
            if "toolCallCancellation" in msg:
                self.cancel(msg["toolCallCancellation"].get("ids", []))
            elif "toolCall" in msg:
                for call in msg["toolCall"].get("functionCalls", []):
                    cid = call["id"]
                    pending.add(cid)
                    t = asyncio.create_task(_run(cid, call["name"], (call.get("args") or {}).get("goal", "")))
                    self._in_flight[cid] = t
                    t.add_done_callback(lambda _, k=cid: self._in_flight.pop(k, None))
            elif sc := msg.get("serverContent"):
                if sc.get("interrupted"):
                    self.cancel()
                if tx := sc.get("outputTranscription", {}).get("text"):
                    transcript.append(tx)
                for p in (sc.get("modelTurn") or {}).get("parts", []):
                    if str((p.get("inlineData") or {}).get("mimeType", "")).startswith("audio/"):
                        audio_bytes += len(base64.b64decode(p["inlineData"]["data"]))
                if sc.get("turnComplete") and not pending:
                    now_ms = (time.perf_counter() - t0) * 1000.0
                    if last_tool_ms is not None and (now_ms - last_tool_ms) < 50.0 and audio_bytes == 0:
                        continue
                    break

        return {
            "transcript": "".join(transcript).strip(),
            "actions": actions,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


__all__ = ["GeminiLiveHelium", "load_api_key"]
