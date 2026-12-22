"""Task loading and strict schema/invariant validation for OSLiveWorld v1."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import jsonschema
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schema" / "task.schema.json"
TASKS_ROOT = REPO_ROOT / "tasks"


@dataclass(frozen=True)
class TaskSpec:
    path: Path
    data: dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def track(self) -> str:
        return str(self.data["track"])

    @property
    def app(self) -> str:
        return str(self.data["app"])

    @property
    def split(self) -> str:
        return str(self.data.get("split", "dev"))

    @property
    def audio_wav(self) -> Path:
        rel = self.data["audio"].get("wav_path", "audio/prompt.wav")
        return self.path.parent / rel


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_task(task_yaml: Path) -> TaskSpec:
    data = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{task_yaml}: root must be a YAML mapping")
    return TaskSpec(path=task_yaml.resolve(), data=data)


def discover_tasks(
    tasks_root: Path = TASKS_ROOT,
    track: str | None = None,
    split: str | None = None,
) -> list[TaskSpec]:
    pattern = f"{track}/*/task.yaml" if track else "*/*/task.yaml"
    tasks = [load_task(p) for p in sorted(tasks_root.glob(pattern))]
    if split is not None:
        tasks = [t for t in tasks if t.split == split]
    return tasks


def validate_tasks(tasks: list[TaskSpec]) -> list[str]:
    """Validate JSON schema + cross-task invariants (unique IDs, track folder match, prosody pairs)."""
    schema = load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    errors: list[str] = []
    seen_ids: set[str] = set()
    prosody_pairs: dict[str, set[str]] = {}
    prefix_groups: dict[str, set[str]] = {}

    for t in tasks:
        for err in sorted(validator.iter_errors(t.data), key=lambda e: list(e.path)):
            loc = ".".join(str(p) for p in err.path) or "<root>"
            errors.append(f"{t.path}: schema error at {loc}: {err.message}")

        tid = t.data.get("id", "<missing>")
        if tid in seen_ids:
            errors.append(f"{t.path}: duplicate task id {tid!r}")
        seen_ids.add(tid)

        if t.path.parent.name != tid:
            errors.append(f"{t.path}: directory name {t.path.parent.name!r} != id {tid!r}")
        if t.path.parents[1].name != t.data.get("track"):
            errors.append(f"{t.path}: parent track dir != task.track {t.data.get('track')!r}")

        audio = t.data.get("audio", {})
        if pair_id := audio.get("prosody_pair_id"):
            prosody_pairs.setdefault(pair_id, set()).add(audio.get("prosody_role", ""))
        if grp := audio.get("shared_prefix_group"):
            prefix_groups.setdefault(grp, set()).add(audio.get("prefix_text", ""))
            if not audio.get("prefix_text"):
                errors.append(f"{t.path}: shared_prefix_group requires audio.prefix_text")

        exp = t.data.get("expected", {})
        if exp.get("outcome") == "multistep" and not exp.get("required_sequence"):
            errors.append(f"{t.path}: multistep outcome requires expected.required_sequence")

    for pid, roles in prosody_pairs.items():
        if roles != {"command", "question"}:
            errors.append(f"prosody_pair_id {pid!r} must have both 'command' and 'question' roles, got {sorted(roles)}")

    for grp, texts in prefix_groups.items():
        if len(texts) != 1:
            errors.append(f"shared_prefix_group {grp!r} has mismatched prefix_text values: {sorted(texts)}")

    return errors
