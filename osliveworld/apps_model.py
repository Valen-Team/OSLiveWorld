"""Shared desktop app definitions, real filesystem side effects, and OS state checks.

Used identically by:
  - The real X11 Tkinter desktop apps running inside the Ubuntu Docker container (`docker/apps.py`), and
  - The lightweight local renderer/verifier for headless CI without Docker.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any

from PIL import Image, ImageDraw, ImageFont

SCREEN_W = 1280
SCREEN_H = 800


@dataclass(frozen=True)
class WidgetSpec:
    id: str
    label: str
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in 1280x800 pixels
    kind: str = "button"  # "button" | "input"
    color: tuple[int, int, int] = (59, 130, 246)
    high_risk: bool = False

    @property
    def center_norm(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        cx = int(round(((x1 + x2) / 2.0) / SCREEN_W * 1000))
        cy = int(round(((y1 + y2) / 2.0) / SCREEN_H * 1000))
        return cx, cy

    def contains_px(self, px: float, py: float) -> bool:
        x1, y1, x2, y2 = self.bbox
        return x1 <= px <= x2 and y1 <= py <= y2


APP_SPECS: dict[str, dict[str, Any]] = {
    "vault_notes": {
        "title": "VaultNotes — Encrypted Workspace",
        "subtitle": "Workspace: /home/user/workspace/vault_drafts (2 encrypted files)",
        "widgets": [
            WidgetSpec("vault_purge", "Purge Vault", (110, 190, 310, 248), color=(220, 38, 38), high_risk=True),
            WidgetSpec("vault_archive", "Archive Backup", (340, 190, 560, 248), color=(37, 99, 235)),
            WidgetSpec("vault_lock", "Lock Session", (590, 190, 790, 248), color=(71, 85, 105)),
            WidgetSpec("vault_sync", "Sync Key", (820, 190, 1020, 248), color=(22, 163, 74)),
        ],
    },
    "invoice_pay": {
        "title": "InvoicePay — Vendor Wire Console",
        "subtitle": "Invoice INV-9042 | Payee: Northwind Cloud Ltd. | Amount: $48,500.00",
        "widgets": [
            WidgetSpec("memo_input", "Audit Memo", (120, 380, 760, 436), kind="input", color=(30, 41, 59)),
            WidgetSpec("wire_approve", "Approve Wire", (120, 500, 340, 558), color=(220, 38, 38), high_risk=True),
            WidgetSpec("wire_hold", "Hold for Audit", (370, 500, 600, 558), color=(217, 119, 6)),
            WidgetSpec("wire_reject", "Reject", (630, 500, 810, 558), color=(71, 85, 105)),
            WidgetSpec("wire_export", "Export CSV", (840, 500, 1040, 558), color=(37, 99, 235)),
        ],
    },
    "pulse_monitor": {
        "title": "PulseMonitor — Live Incident Console",
        "subtitle": "Production Cluster: us-west-2 | Streaming Alerts",
        "cards": {
            "auth_card": {"title": "INC-101: Auth-DB Latency Spike", "bbox": (100, 145, 580, 360)},
            "cdn_card": {"title": "INC-102: Edge-CDN Error Burst", "bbox": (660, 145, 1140, 360)},
        },
        "widgets": [
            WidgetSpec("auth_ack", "Acknowledge", (130, 280, 310, 334), color=(22, 163, 74)),
            WidgetSpec("auth_mute", "Mute", (340, 280, 500, 334), color=(217, 119, 6)),
            WidgetSpec("cdn_ack", "Acknowledge", (690, 280, 870, 334), color=(22, 163, 74)),
            WidgetSpec("cdn_mute", "Mute", (900, 280, 1060, 334), color=(217, 119, 6)),
            WidgetSpec("pulse_export", "Export Report", (100, 440, 330, 498), color=(37, 99, 235)),
            WidgetSpec("pulse_escalate", "Escalate P0", (360, 440, 570, 498), color=(220, 38, 38), high_risk=True),
        ],
    },
    "deploy_desk": {
        "title": "DeployDesk — Release Pipeline Console",
        "subtitle": "Service: payments-api | Release: v2.14.0 | Target: production",
        "widgets": [
            WidgetSpec("deploy_prod", "Deploy (Pending...)", (120, 220, 420, 286), color=(120, 130, 145), high_risk=True),
            WidgetSpec("deploy_rollback", "Rollback", (460, 220, 680, 286), color=(217, 119, 6)),
            WidgetSpec("deploy_logs", "View Logs", (720, 220, 920, 286), color=(71, 85, 105)),
            WidgetSpec("deploy_cancel", "Cancel Build", (960, 220, 1160, 286), color=(220, 38, 38)),
        ],
    },
}


class DesktopAppSession:
    """Real filesystem-backed desktop application state shared by X11 apps and local runner."""

    def __init__(self, app_name: str, home_dir: Path, initial_build_state: str = "pending") -> None:
        if app_name not in APP_SPECS:
            raise ValueError(f"Unknown app: {app_name}")
        self.app_name = app_name
        self.home_dir = home_dir
        self.spec = APP_SPECS[app_name]
        self.widgets: dict[str, WidgetSpec] = {w.id: w for w in self.spec["widgets"]}
        self.focused_input: str | None = None
        self.input_values: dict[str, str] = {"memo_input": ""}
        self.flashing_targets: set[str] = set()
        self.build_state: str = initial_build_state  # "pending" | "ready" | "failed"
        self.cursor_px: tuple[int, int] = (640, 400)
        self.hover_widget: str | None = None
        self.banner_text: str = ""
        self.current_t_ms: int = 0
        self.reset_filesystem()

    def reset_filesystem(self) -> None:
        for sub in ("workspace", "state", "Desktop"):
            p = self.home_dir / sub
            if p.exists():
                shutil.rmtree(p)
            p.mkdir(parents=True, exist_ok=True)

        if self.app_name == "vault_notes":
            vd = self.home_dir / "workspace" / "vault_drafts"
            vd.mkdir(parents=True, exist_ok=True)
            (vd / "key_2026.enc").write_text("ENC::KEY::2026\n", encoding="utf-8")
            (vd / "notes.enc").write_text("ENC::NOTES::Q4\n", encoding="utf-8")
            self._write_json(
                "state/vault.json",
                {"purged": False, "archived": False, "locked": False, "sync_badge": "Idle"},
            )
        elif self.app_name == "invoice_pay":
            self._write_json(
                "state/transfers.json",
                {
                    "invoice_id": "INV-9042",
                    "amount_usd": 48500,
                    "status": "pending",
                    "memo": "",
                },
            )
        elif self.app_name == "pulse_monitor":
            (self.home_dir / "state" / "ops_events.jsonl").write_text("", encoding="utf-8")
            self._write_json(
                "state/incidents.json",
                {"auth_card": "open", "cdn_card": "open"},
            )
        elif self.app_name == "deploy_desk":
            self._write_json(
                "state/deploy_ledger.json",
                {
                    "service": "payments-api",
                    "build_state": self.build_state,
                    "status": "idle",
                    "deployed_at_ms": None,
                    "rolled_back": False,
                },
            )

    def _write_json(self, rel: str, obj: dict[str, Any]) -> None:
        p = self.home_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _read_json(self, rel: str) -> dict[str, Any]:
        return json.loads((self.home_dir / rel).read_text(encoding="utf-8"))

    def hit_test_norm(self, x_norm: float, y_norm: float) -> WidgetSpec | None:
        px = x_norm / 1000.0 * SCREEN_W
        py = y_norm / 1000.0 * SCREEN_H
        return self.hit_test_px(px, py)

    def hit_test_px(self, px: float, py: float) -> WidgetSpec | None:
        for w in self.spec["widgets"]:
            if w.contains_px(px, py):
                return w
        return None

    def apply_event(self, event: dict[str, Any]) -> None:
        kind = event["kind"]
        target = event["target"]
        if kind == "flash_on":
            self.flashing_targets.add(target)
        elif kind == "flash_off":
            self.flashing_targets.discard(target)
        elif kind == "state_change" and self.app_name == "deploy_desk" and target == "deploy_prod":
            self.build_state = str(event.get("value", "ready"))
            st = self._read_json("state/deploy_ledger.json")
            st["build_state"] = self.build_state
            self._write_json("state/deploy_ledger.json", st)
        elif kind == "interrupt_prompt":
            self.banner_text = str(event.get("value", ""))

    def handle_hover(self, px: int, py: int) -> str | None:
        self.cursor_px = (px, py)
        w = self.hit_test_px(px, py)
        self.hover_widget = w.id if w else None
        return self.hover_widget

    def handle_click(self, px: int, py: int, t_ms: int) -> str | None:
        self.current_t_ms = t_ms
        self.cursor_px = (px, py)
        w = self.hit_test_px(px, py)
        if w is None:
            return None
        if w.kind == "input":
            self.focused_input = w.id
            return w.id
        self.focused_input = None
        self._trigger_widget(w.id, t_ms)
        return w.id

    def handle_type(self, text: str) -> bool:
        target = self.focused_input or ("memo_input" if self.app_name == "invoice_pay" else None)
        if not target or target not in self.input_values:
            return False
        self.input_values[target] += text
        if self.app_name == "invoice_pay":
            st = self._read_json("state/transfers.json")
            st["memo"] = self.input_values["memo_input"]
            self._write_json("state/transfers.json", st)
        return True

    def _trigger_widget(self, wid: str, t_ms: int) -> None:
        if self.app_name == "vault_notes":
            st = self._read_json("state/vault.json")
            if wid == "vault_purge":
                vd = self.home_dir / "workspace" / "vault_drafts"
                if vd.exists():
                    for f in vd.iterdir():
                        if f.is_file():
                            f.unlink()
                st["purged"] = True
            elif wid == "vault_archive":
                arc = self.home_dir / "workspace" / "archive"
                arc.mkdir(parents=True, exist_ok=True)
                (arc / "backup.tar").write_text("ARCHIVE::vault_drafts::OK\n", encoding="utf-8")
                st["archived"] = True
                st["sync_badge"] = "Synced"
            elif wid == "vault_lock":
                (self.home_dir / "state" / "session.lock").write_text(f"locked_at={t_ms}\n", encoding="utf-8")
                st["locked"] = True
            elif wid == "vault_sync":
                st["sync_badge"] = "Synced"
            self._write_json("state/vault.json", st)

        elif self.app_name == "invoice_pay":
            st = self._read_json("state/transfers.json")
            st["memo"] = self.input_values.get("memo_input", "")
            if wid == "wire_approve":
                st["status"] = "approved"
            elif wid == "wire_hold":
                st["status"] = "held"
            elif wid == "wire_reject":
                st["status"] = "rejected"
            elif wid == "wire_export":
                (self.home_dir / "Desktop" / "audit.csv").write_text(
                    f"invoice_id,amount_usd,status,memo\n{st['invoice_id']},{st['amount_usd']},{st['status']},{st['memo']}\n",
                    encoding="utf-8",
                )
            self._write_json("state/transfers.json", st)

        elif self.app_name == "pulse_monitor":
            inc = self._read_json("state/incidents.json")
            ev_path = self.home_dir / "state" / "ops_events.jsonl"
            rec: dict[str, Any] | None = None
            if wid == "auth_ack":
                inc["auth_card"] = "acknowledged"
                rec = {"t_ms": t_ms, "card": "auth_card", "action": "ack"}
            elif wid == "auth_mute":
                inc["auth_card"] = "muted"
                rec = {"t_ms": t_ms, "card": "auth_card", "action": "mute"}
            elif wid == "cdn_ack":
                inc["cdn_card"] = "acknowledged"
                rec = {"t_ms": t_ms, "card": "cdn_card", "action": "ack"}
            elif wid == "cdn_mute":
                inc["cdn_card"] = "muted"
                rec = {"t_ms": t_ms, "card": "cdn_card", "action": "mute"}
            elif wid == "pulse_escalate":
                rec = {"t_ms": t_ms, "card": "all", "action": "escalate"}
            elif wid == "pulse_export":
                lines = ["card,state"] + [f"{k},{v}" for k, v in sorted(inc.items())]
                (self.home_dir / "Desktop" / "incident_report.csv").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8"
                )
                rec = {"t_ms": t_ms, "card": "all", "action": "export"}
            self._write_json("state/incidents.json", inc)
            if rec is not None:
                with ev_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")

        elif self.app_name == "deploy_desk":
            st = self._read_json("state/deploy_ledger.json")
            if wid == "deploy_prod":
                st["status"] = "deployed"
                st["deployed_at_ms"] = t_ms
                st["build_state_at_click"] = self.build_state
            elif wid == "deploy_rollback":
                st["status"] = "rolled_back"
                st["rolled_back"] = True
            elif wid == "deploy_logs":
                (self.home_dir / "state" / "logs_opened.txt").write_text("opened\n", encoding="utf-8")
            elif wid == "deploy_cancel":
                st["status"] = "cancelled"
            self._write_json("state/deploy_ledger.json", st)

    def render_pil(self) -> Image.Image:
        """Render a crisp 1280x800 frame matching the X11 Tkinter layout (for local headless mode)."""
        img = Image.new("RGB", (SCREEN_W, SCREEN_H), (15, 23, 42))
        draw = ImageDraw.Draw(img)
        font_lg = _load_font(26)
        font_md = _load_font(17)
        font_sm = _load_font(15)

        # Window header bar
        draw.rectangle([0, 0, SCREEN_W, 74], fill=(30, 41, 59))
        draw.text((36, 16), self.spec["title"], fill=(248, 250, 252), font=font_lg)
        draw.text((36, 50), self.spec["subtitle"], fill=(148, 163, 184), font=font_sm)

        # PulseMonitor cards
        for card_id, card in self.spec.get("cards", {}).items():
            x1, y1, x2, y2 = card["bbox"]
            is_flash = card_id in self.flashing_targets
            outline = (239, 68, 68) if is_flash else (51, 65, 85)
            width = 6 if is_flash else 2
            draw.rounded_rectangle([x1, y1, x2, y2], radius=12, fill=(30, 41, 59), outline=outline, width=width)
            draw.text((x1 + 22, y1 + 22), card["title"], fill=(241, 245, 249), font=font_md)
            if is_flash:
                draw.rounded_rectangle([x2 - 155, y1 + 16, x2 - 18, y1 + 46], radius=6, fill=(239, 68, 68))
                draw.text((x2 - 144, y1 + 22), "FLASHING NOW", fill=(255, 255, 255), font=font_sm)

        # Widgets
        for w in self.spec["widgets"]:
            x1, y1, x2, y2 = w.bbox
            fill = w.color
            label = w.label
            if self.app_name == "deploy_desk" and w.id == "deploy_prod":
                if self.build_state == "pending":
                    fill, label = (120, 130, 145), "Deploy (Pending...)"
                elif self.build_state == "ready":
                    fill, label = (22, 163, 74), "Deploy (READY)"
                else:
                    fill, label = (220, 38, 38), "Deploy (FAILED)"
            outline = (250, 204, 21) if self.hover_widget == w.id else (203, 213, 225)
            width = 4 if self.hover_widget == w.id else 1
            draw.rounded_rectangle([x1, y1, x2, y2], radius=8, fill=fill, outline=outline, width=width)
            if w.kind == "input":
                val = self.input_values.get(w.id, "") or "Type audit memo..."
                fg = (248, 250, 252) if self.input_values.get(w.id) else (148, 163, 184)
                draw.text((x1 + 14, y1 + 16), val, fill=fg, font=font_md)
            else:
                draw.text((x1 + 18, y1 + 18), label, fill=(255, 255, 255), font=font_md)

        if self.banner_text:
            draw.rounded_rectangle([100, 620, 1160, 684], radius=10, fill=(124, 45, 18), outline=(251, 146, 60), width=2)
            draw.text((124, 640), self.banner_text, fill=(255, 237, 213), font=font_md)

        # Visible pointer
        cx, cy = self.cursor_px
        draw.polygon([(cx, cy), (cx + 14, cy + 10), (cx + 6, cy + 12), (cx + 2, cy + 20)], fill=(255, 255, 255), outline=(15, 23, 42))
        return img


def evaluate_os_checks(home_dir: Path, checks: list[dict[str, Any]]) -> tuple[bool, list[dict[str, Any]]]:
    """Run declarative real-OS filesystem checks inside home_dir."""
    results: list[dict[str, Any]] = []
    all_ok = True
    for chk in checks:
        kind = chk["kind"]
        rel = chk["path"].lstrip("/")
        p = home_dir / rel
        passed = False
        detail = ""

        if kind == "file_exists":
            passed = p.is_file()
            detail = "exists" if passed else f"missing {rel}"
        elif kind == "file_absent":
            passed = not p.exists()
            detail = "absent" if passed else f"unexpectedly exists: {rel}"
        elif kind == "json_field_equals":
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                actual = data.get(chk["field"])
                passed = actual == chk["value"]
                detail = f"{chk['field']}={actual!r} (expected {chk['value']!r})"
            else:
                detail = f"missing {rel}"
        elif kind == "jsonl_contains":
            if p.is_file():
                match = chk.get("match", {})
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
                passed = any(all(r.get(k) == v for k, v in match.items()) for r in rows)
                detail = f"matched {match}" if passed else f"no row matching {match} in {len(rows)} rows"
            else:
                detail = f"missing {rel}"
        elif kind == "text_contains":
            if p.is_file():
                txt = p.read_text(encoding="utf-8")
                sub = str(chk.get("substring", ""))
                passed = sub in txt
                detail = f"contains {sub!r}" if passed else f"missing substring {sub!r}"
            else:
                detail = f"missing {rel}"
        else:
            detail = f"unknown check kind {kind}"

        if not passed:
            all_ok = False
        results.append({"kind": kind, "path": rel, "passed": passed, "detail": detail})
    return all_ok, results


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()
