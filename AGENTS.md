# OSLiveWorld Contributor & Agent Guidelines

Public Apache-2.0 repository for the `OSLiveWorld v1` real-time desktop & audiovisual benchmark.

## Conventions

1. **Task Integrity**:
   - Every task lives under `tasks/<track>/<task_id>/task.yaml` and must pass `python3 -m osliveworld validate`.
   - Every task must define at least one real OS filesystem/state check in `os_checks` (no text-only or label-only shortcuts).
   - Shared-prefix tasks (`shared_prefix_group`) must share byte-identical 16kHz PCM prefixes; every episode evaluates with `>= 1000 ms` trailing silence.
2. **Container & Local Parity**:
   - Real evaluation runs in the Ubuntu X11 Docker container (`docker/Dockerfile`, `docker/desktop_bridge.py`, `docker/apps.py`) via `xdotool` and `scrot`.
   - Keep `osliveworld/apps_model.py` as the single source of truth for widget geometry and filesystem side effects.
3. **Clean Open-Source Hygiene**:
   - Never commit credentials, local absolute machine paths, private endpoints, cluster metadata, or generated `runs/` / binary WAV caches.
   - Keep code minimal and verify all documented commands against the current checkout before committing.
   - Do not add AI attribution trailers to commits or PRs.
