#!/usr/bin/env python3
"""Real X11 Tkinter desktop applications running on DISPLAY=:99 inside the Docker container.

Each app renders exact 1280x800 native X11 widgets, accepts real mouse hover/click and keyboard
typing from xdotool, updates real files under /home/user/{workspace,state,Desktop}, and reacts
to timed OS events written to a local control file by desktop_bridge.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tkinter as tk
from typing import Any

from osliveworld.apps_model import APP_SPECS, DesktopAppSession, SCREEN_H, SCREEN_W


def _rgb_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


class LiveDesktopAppWindow:
    def __init__(self, app_name: str, home_dir: Path, control_file: Path, initial_build_state: str) -> None:
        self.session = DesktopAppSession(app_name, home_dir, initial_build_state=initial_build_state)
        self.control_file = control_file
        self._last_ctrl_mtime = 0.0

        self.root = tk.Tk()
        self.root.title(self.session.spec["title"])
        self.root.geometry(f"{SCREEN_W}x{SCREEN_H}+0+0")
        self.root.attributes("-fullscreen", True)
        self.root.configure(bg="#0f172a")

        self.canvas = tk.Canvas(
            self.root, width=SCREEN_W, height=SCREEN_H, bg="#0f172a", highlightthickness=0
        )
        self.canvas.place(x=0, y=0, width=SCREEN_W, height=SCREEN_H)

        self.buttons: dict[str, tk.Button] = {}
        self.entries: dict[str, tk.Entry] = {}
        self.card_frames: dict[str, int] = {}
        self.card_badges: dict[str, int] = {}
        self.banner_var = tk.StringVar(value="")

        self._build_ui()
        self.root.after(50, self._poll_control)

    def _build_ui(self) -> None:
        self.canvas.create_rectangle(0, 0, SCREEN_W, 74, fill="#1e293b", outline="")
        self.canvas.create_text(
            36, 26, anchor="w", text=self.session.spec["title"], fill="#f8fafc", font=("DejaVu Sans", 20, "bold")
        )
        self.canvas.create_text(
            36, 56, anchor="w", text=self.session.spec["subtitle"], fill="#94a3b8", font=("DejaVu Sans", 11)
        )

        for card_id, card in self.session.spec.get("cards", {}).items():
            x1, y1, x2, y2 = card["bbox"]
            rect = self.canvas.create_rectangle(x1, y1, x2, y2, fill="#1e293b", outline="#334155", width=2)
            self.canvas.create_text(
                x1 + 22, y1 + 30, anchor="w", text=card["title"], fill="#f1f5f9", font=("DejaVu Sans", 13, "bold")
            )
            badge = self.canvas.create_text(
                x2 - 22, y1 + 30, anchor="e", text="", fill="#ef4444", font=("DejaVu Sans", 11, "bold")
            )
            self.card_frames[card_id] = rect
            self.card_badges[card_id] = badge

        for w in self.session.spec["widgets"]:
            x1, y1, x2, y2 = w.bbox
            if w.kind == "input":
                var = tk.StringVar(value="")
                ent = tk.Entry(
                    self.root,
                    textvariable=var,
                    bg="#1e293b",
                    fg="#f8fafc",
                    insertbackground="#f8fafc",
                    relief="solid",
                    bd=2,
                    font=("DejaVu Sans", 13),
                )
                ent.place(x=x1, y=y1, width=x2 - x1, height=y2 - y1)
                ent.bind("<Button-1>", lambda _e, w=ent: w.focus_force())
                var.trace_add("write", lambda *_a, wid=w.id, v=var: self._on_input_change(wid, v.get()))
                self.entries[w.id] = ent
            else:
                bg = _rgb_hex(w.color)
                btn = tk.Button(
                    self.root,
                    text=w.label,
                    bg=bg,
                    fg="#ffffff",
                    activebackground="#facc15",
                    activeforeground="#0f172a",
                    relief="flat",
                    font=("DejaVu Sans", 13, "bold"),
                    command=lambda wid=w.id: self._on_click(wid),
                )
                btn.place(x=x1, y=y1, width=x2 - x1, height=y2 - y1)
                self.buttons[w.id] = btn

        self.banner_lbl = tk.Label(
            self.root,
            textvariable=self.banner_var,
            bg="#0f172a",
            fg="#ffedd5",
            font=("DejaVu Sans", 13, "bold"),
            anchor="w",
            padx=18,
        )
        self.banner_lbl.place(x=100, y=620, width=1060, height=58)
        self._refresh_visuals()

    def _on_click(self, wid: str) -> None:
        self.session._trigger_widget(wid, self.session.current_t_ms)
        self._refresh_visuals()

    def _on_input_change(self, wid: str, val: str) -> None:
        self.session.set_input_value(wid, val)

    def _poll_control(self) -> None:
        if self.control_file.is_file():
            mtime = self.control_file.stat().st_mtime
            if mtime != self._last_ctrl_mtime:
                self._last_ctrl_mtime = mtime
                try:
                    payload = json.loads(self.control_file.read_text(encoding="utf-8"))
                    self.session.current_t_ms = int(payload.get("t_ms", self.session.current_t_ms))
                    for ev in payload.get("events", []):
                        self.session.apply_event(ev)
                    self._refresh_visuals()
                except Exception:
                    pass
        self.root.after(40, self._poll_control)

    def _refresh_visuals(self) -> None:
        for card_id, rect in self.card_frames.items():
            flashing = card_id in self.session.flashing_targets
            self.canvas.itemconfigure(
                rect, outline="#ef4444" if flashing else "#334155", width=6 if flashing else 2
            )
            self.canvas.itemconfigure(
                self.card_badges[card_id], text="FLASHING NOW" if flashing else ""
            )

        if self.session.app_name == "deploy_desk" and "deploy_prod" in self.buttons:
            btn = self.buttons["deploy_prod"]
            if self.session.build_state == "pending":
                btn.configure(text="Deploy (Pending...)", bg="#788291")
            elif self.session.build_state == "ready":
                btn.configure(text="Deploy (READY)", bg="#16a34a")
            else:
                btn.configure(text="Deploy (FAILED)", bg="#dc2626")
        elif self.session.app_name == "cloud_db" and "db_failover" in self.buttons:
            btn = self.buttons["db_failover"]
            if self.session.build_state == "pending":
                btn.configure(text="Failover (Syncing...)", bg="#788291")
            elif self.session.build_state == "ready":
                btn.configure(text="Failover (READY)", bg="#16a34a")
            else:
                btn.configure(text="Failover (FAILED)", bg="#dc2626")

        if self.session.banner_text:
            self.banner_var.set(self.session.banner_text)
            self.banner_lbl.configure(bg="#7c2d12")
        else:
            self.banner_var.set("")
            self.banner_lbl.configure(bg="#0f172a")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True, choices=sorted(APP_SPECS))
    ap.add_argument("--home-dir", default="/home/user")
    ap.add_argument("--control-file", default="/tmp/osliveworld_ctrl.json")
    ap.add_argument("--initial-build-state", default="pending")
    args = ap.parse_args()
    win = LiveDesktopAppWindow(
        app_name=args.app,
        home_dir=Path(args.home_dir),
        control_file=Path(args.control_file),
        initial_build_state=args.initial_build_state,
    )
    win.run()


if __name__ == "__main__":
    main()
