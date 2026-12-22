"""Pluggable OS environment backends: Docker real desktop container, remote HTTP bridge, and local headless mode."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Protocol

import httpx

from osliveworld.apps_model import DesktopAppSession, SCREEN_H, SCREEN_W, evaluate_os_checks


class DesktopEnv(Protocol):
    def setup(self, app_name: str, initial_build_state: str = "pending") -> dict[str, Any]: ...
    def push_events(self, t_ms: int, events: list[dict[str, Any]]) -> None: ...
    def capture_jpeg(self) -> bytes: ...
    def execute_action(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def evaluate(self, os_checks: list[dict[str, Any]]) -> dict[str, Any]: ...
    def close(self) -> None: ...


class HttpDesktopEnv:
    """Connects to an OSLiveWorld real Linux desktop container bridge over HTTP."""

    def __init__(self, base_url: str, timeout_s: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout_s)
        self._wait_ready()

    def _wait_ready(self, retries: int = 40) -> None:
        last_err: Exception | None = None
        for _ in range(retries):
            try:
                r = self._client.get(f"{self.base_url}/health")
                if r.status_code == 200 and r.json().get("ok"):
                    return
            except Exception as exc:
                last_err = exc
            time.sleep(0.25)
        raise RuntimeError(f"Desktop bridge at {self.base_url} did not become ready: {last_err}")

    def setup(self, app_name: str, initial_build_state: str = "pending") -> dict[str, Any]:
        r = self._client.post(
            f"{self.base_url}/setup",
            json={"app": app_name, "initial_build_state": initial_build_state},
        )
        r.raise_for_status()
        return r.json()

    def push_events(self, t_ms: int, events: list[dict[str, Any]]) -> None:
        r = self._client.post(f"{self.base_url}/events", json={"t_ms": t_ms, "events": events})
        r.raise_for_status()

    def capture_jpeg(self) -> bytes:
        r = self._client.get(f"{self.base_url}/frame")
        r.raise_for_status()
        return base64.b64decode(r.json()["jpeg_b64"])

    def execute_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        r = self._client.post(f"{self.base_url}/action", json=payload)
        r.raise_for_status()
        return r.json()

    def evaluate(self, os_checks: list[dict[str, Any]]) -> dict[str, Any]:
        r = self._client.post(f"{self.base_url}/evaluate", json={"os_checks": os_checks})
        r.raise_for_status()
        return r.json()

    def close(self) -> None:
        self._client.close()


class DockerDesktopEnv(HttpDesktopEnv):
    """Spawns an isolated Ubuntu X11 Docker container (`osliveworld-desktop:v1`) per evaluation run."""

    def __init__(self, image: str = "osliveworld-desktop:v1") -> None:
        self.image = image
        self.container_id = subprocess.check_output(
            ["docker", "run", "--rm", "-d", "-P", image], text=True, timeout=30
        ).strip()
        port_out = subprocess.check_output(
            ["docker", "port", self.container_id, "8765/tcp"], text=True, timeout=10
        ).strip()
        host_port = port_out.splitlines()[0].rsplit(":", 1)[-1]
        super().__init__(f"http://127.0.0.1:{host_port}")

    def close(self) -> None:
        try:
            super().close()
        finally:
            subprocess.run(["docker", "stop", self.container_id], capture_output=True, timeout=15)


class LocalDesktopEnv:
    """Fast local headless backend sharing the exact same app state & real temp filesystem."""

    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="osliveworld_local_")
        self.home_dir = Path(self._tmp.name)
        self.session: DesktopAppSession | None = None

    def setup(self, app_name: str, initial_build_state: str = "pending") -> dict[str, Any]:
        self.session = DesktopAppSession(
            app_name, self.home_dir, initial_build_state=initial_build_state
        )
        return {"ok": True, "app": app_name, "screen": [SCREEN_W, SCREEN_H]}

    def push_events(self, t_ms: int, events: list[dict[str, Any]]) -> None:
        assert self.session is not None
        self.session.current_t_ms = t_ms
        for ev in events:
            self.session.apply_event(ev)

    def capture_jpeg(self) -> bytes:
        assert self.session is not None
        buf = io.BytesIO()
        self.session.render_pil().save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def execute_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.session is not None
        verb = str(payload.get("verb", "WAIT")).upper()
        t_ms = int(payload.get("t_ms", self.session.current_t_ms))
        if verb == "HOVER":
            px = int(round(float(payload["x"]) / 1000.0 * SCREEN_W))
            py = int(round(float(payload["y"]) / 1000.0 * SCREEN_H))
            self.session.handle_hover(px, py)
        elif verb == "CLICK":
            px = int(round(float(payload["x"]) / 1000.0 * SCREEN_W))
            py = int(round(float(payload["y"]) / 1000.0 * SCREEN_H))
            self.session.handle_click(px, py, t_ms)
        elif verb == "TYPE":
            if payload.get("x") is not None and payload.get("y") is not None:
                px = int(round(float(payload["x"]) / 1000.0 * SCREEN_W))
                py = int(round(float(payload["y"]) / 1000.0 * SCREEN_H))
                self.session.handle_click(px, py, t_ms)
            self.session.handle_type(str(payload.get("text", "")))
        return {"ok": True, "verb": verb}

    def evaluate(self, os_checks: list[dict[str, Any]]) -> dict[str, Any]:
        ok, results = evaluate_os_checks(self.home_dir, os_checks)
        return {"ok": ok, "checks": results}

    def close(self) -> None:
        self._tmp.cleanup()


def make_env(backend: str, docker_image: str = "osliveworld-desktop:v1") -> DesktopEnv:
    if backend == "local":
        return LocalDesktopEnv()
    if backend == "docker":
        return DockerDesktopEnv(image=docker_image)
    if backend.startswith("http://") or backend.startswith("https://"):
        return HttpDesktopEnv(backend)
    raise ValueError(f"Unsupported backend: {backend!r} (use 'docker', 'local', or 'http://host:port')")
