#!/usr/bin/env python3
"""In-container real Linux OS desktop bridge (HTTP on :8765).

Manages:
  - Launching real X11 desktop apps on DISPLAY=:99
  - Capturing real X11 screenshots with pointer (`scrot -p`)
  - Injecting real X11 pointer/keyboard input (`xdotool`)
  - Advancing scheduled OS visual/state events
  - Running real OS filesystem verification checks (`os_checks`)
"""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from PIL import Image

from osliveworld.apps_model import APP_SPECS, SCREEN_H, SCREEN_W, evaluate_os_checks

HOME_DIR = Path(os.environ.get("OSLIVEWORLD_HOME", "/home/user"))
CTRL_FILE = Path("/tmp/osliveworld_ctrl.json")
FRAME_PATH = Path("/tmp/osliveworld_frame.png")
DISPLAY = os.environ.get("DISPLAY", ":99")


def _write_ctrl(payload: dict[str, Any]) -> None:
    tmp = CTRL_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(CTRL_FILE)


class ContainerState:
    def __init__(self) -> None:
        self.app_proc: subprocess.Popen[str] | None = None
        self.app_name: str | None = None
        self.t_ms: int = 0
        self.applied_events: list[dict[str, Any]] = []

    def stop_app(self) -> None:
        if self.app_proc and self.app_proc.poll() is None:
            self.app_proc.terminate()
            try:
                self.app_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.app_proc.kill()
        self.app_proc = None

    def setup(self, app_name: str, initial_build_state: str = "pending") -> dict[str, Any]:
        if app_name not in APP_SPECS:
            raise ValueError(f"Unknown app: {app_name}")
        self.stop_app()
        self.app_name = app_name
        self.t_ms = 0
        self.applied_events = []
        _write_ctrl({"t_ms": 0, "events": []})

        repo_root = Path(__file__).resolve().parents[1]
        env = {**os.environ, "DISPLAY": DISPLAY, "PYTHONPATH": str(repo_root)}
        self.app_proc = subprocess.Popen(
            [
                sys.executable,
                str(repo_root / "docker" / "apps.py"),
                "--app",
                app_name,
                "--home-dir",
                str(HOME_DIR),
                "--control-file",
                str(CTRL_FILE),
                "--initial-build-state",
                initial_build_state,
            ],
            env=env,
        )
        # Wait for window & initial state files to appear
        time.sleep(0.8)
        self._xdotool("mousemove", str(SCREEN_W // 2), str(SCREEN_H // 2))
        return {"ok": True, "app": app_name, "screen": [SCREEN_W, SCREEN_H]}

    def _xdotool(self, *args: str) -> None:
        env = {**os.environ, "DISPLAY": DISPLAY}
        subprocess.run(["xdotool", *args], env=env, check=True, timeout=5)

    def push_events(self, t_ms: int, events: list[dict[str, Any]]) -> None:
        self.t_ms = t_ms
        self.applied_events.extend(events)
        _write_ctrl({"t_ms": t_ms, "events": events})
        if events:
            time.sleep(0.12)

    def execute_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        verb = str(payload.get("verb", "WAIT")).upper()
        self.t_ms = int(payload.get("t_ms", self.t_ms))
        _write_ctrl({"t_ms": self.t_ms, "events": []})

        if verb in ("HOVER", "CLICK"):
            x_norm = float(payload["x"])
            y_norm = float(payload["y"])
            px = max(0, min(SCREEN_W - 1, int(round(x_norm / 1000.0 * SCREEN_W))))
            py = max(0, min(SCREEN_H - 1, int(round(y_norm / 1000.0 * SCREEN_H))))
            if verb == "HOVER":
                self._xdotool("mousemove", str(px), str(py))
                time.sleep(0.03)
            else:
                self._xdotool("mousemove", str(px), str(py), "click", "1")
                time.sleep(0.12)
            return {"ok": True, "verb": verb, "px": [px, py]}
        if verb == "TYPE":
            text = str(payload.get("text", ""))
            if "x" in payload and "y" in payload:
                px = int(round(float(payload["x"]) / 1000.0 * SCREEN_W))
                py = int(round(float(payload["y"]) / 1000.0 * SCREEN_H))
                self._xdotool("mousemove", str(px), str(py), "click", "1")
                time.sleep(0.15)
            self._xdotool("type", "--clearmodifiers", "--delay", "15", "--", text)
            time.sleep(0.15)
            return {"ok": True, "verb": "TYPE", "length": len(text)}
        return {"ok": True, "verb": verb}

    def capture_jpeg(self) -> bytes:
        env = {**os.environ, "DISPLAY": DISPLAY}
        subprocess.run(["scrot", "-o", "-p", str(FRAME_PATH)], env=env, check=True, timeout=5)
        with Image.open(FRAME_PATH) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=85)
            return buf.getvalue()

    def evaluate(self, checks: list[dict[str, Any]]) -> dict[str, Any]:
        ok, results = evaluate_os_checks(HOME_DIR, checks)
        return {"ok": ok, "checks": results}


STATE = ContainerState()


class BridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"ok": True, "display": DISPLAY, "app": STATE.app_name})
        elif self.path == "/frame":
            jpg = STATE.capture_jpeg()
            self._send_json(
                200,
                {
                    "ok": True,
                    "width": SCREEN_W,
                    "height": SCREEN_H,
                    "jpeg_b64": base64.b64encode(jpg).decode("ascii"),
                },
            )
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        try:
            body = self._read_json()
            if self.path == "/setup":
                res = STATE.setup(
                    body["app"], initial_build_state=body.get("initial_build_state", "pending")
                )
                self._send_json(200, res)
            elif self.path == "/events":
                STATE.push_events(int(body.get("t_ms", 0)), list(body.get("events", [])))
                self._send_json(200, {"ok": True})
            elif self.path == "/action":
                res = STATE.execute_action(body)
                self._send_json(200, res)
            elif self.path == "/evaluate":
                res = STATE.evaluate(list(body.get("os_checks", [])))
                self._send_json(200, res)
            else:
                self._send_json(404, {"error": "not found"})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})


def main() -> None:
    port = int(os.environ.get("OSLIVEWORLD_PORT", "8765"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), BridgeHandler)
    print(f"OSLiveWorld desktop bridge listening on 0.0.0.0:{port} (DISPLAY={DISPLAY})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
