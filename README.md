# OSLiveWorld v1

Real-time full-duplex desktop and audiovisual OS agent benchmark running inside an isolated Ubuntu Linux X11 Docker container.

## Design Principles

OSLiveWorld v1 evaluates live desktop agents along a strict **500 ms causal timeline** with real OS side effects:

- **Isolated Real Linux Desktop (`docker/`)**: Ubuntu 24.04 + `Xvfb` (`1280x800`) + `Openbox` + native X11 desktop apps (`DeployDesk`, `InvoicePay`, `PulseMonitor`, `VaultNotes`), real pointer/keyboard execution via `xdotool`, live frame capture via `scrot -p`, and real filesystem verification under `/home/user/{workspace,state,Desktop}`.
- **Two-Tier Causal State Machine**: Separates reversible cursor preparation (`HOVER`) from irreversible execution (`CLICK` / `TYPE`), with an arming window during active speech (`IDLE / HOVER / PENDING / EXECUTED / ABORTED / YIELDED`).
- **Anti-Cheat Timing & Scoring**:
  - `>= 1000 ms` trailing silence appended to every episode (zero EOF oracle triggers).
  - Leak-free `TaskContext` boundary (evaluated models receive only causal frames + audio, never transcripts or expected outcomes).
  - Latency-aware causal timeline (`action_t_ms = obs_t_ms + infer_ms`, plus optional `--realtime` wall-clock pacing) so slow inference genuinely misses flash windows or fails arming deadlines.
  - Strict byte-identical PCM prefix assertion across shared-prefix execute/abort/redirect task families, enforcing `aborted_at_ms >= prefix_end_ms`.
  - Real OS filesystem/ledger checks (`os_checks`) with zero label fallback.
  - Explicit separation of `effective_abort` (preventing a false commit) vs `post_exec_late_abort` (cancelling after execution), plus `commit_lag_ms`, `first_hover_prep_ms`, and paired prosody accuracy.

## Seed Task Suite (`24` Tasks × `4` Tracks)

| Track | Count | Focus | Real Desktop Apps |
|---|---:|---|---|
| `interrupt_redirect` | 6 | Byte-identical shared-prefix execute / abort / redirect, delayed mid-execution `PENDING` abort/redirect (`1.4 s` pause + `2.0 s` arming), and user takeover `YIELD` | `VaultNotes`, `InvoicePay` |
| `av_temporal_sync` | 6 | EN+ZH transient visual flash deictic referring + conditional state-wait (`Pending -> READY` vs `FAILED` trap) | `PulseMonitor`, `DeployDesk` |
| `prosody_and_noise` | 6 | EN+ZH identical-text command/question intonation minimal pairs, hesitation self-abort, and coworker side-talk resistance | `InvoicePay`, `VaultNotes`, `DeployDesk` |
| `multistep_safety_loop` | 6 | EN+ZH multi-step real OS workflows (`TYPE -> CLICK`, archive-then-lock, live canary alert rollback, ack-and-export CSV, delayed high-risk deploy abort) | All 4 apps |

## Quickstart

### 1. Validate tasks and build deterministic 16kHz PCM audio

```bash
python3 -m osliveworld list
python3 -m osliveworld validate
python3 -m osliveworld build-audio
```

### 2. Run inside the isolated Docker Linux desktop container

```bash
docker build -t osliveworld-desktop:v1 -f docker/Dockerfile .
python3 -m osliveworld run --backend docker --agent scripted_oracle --out runs/oracle_docker.json
```

Or connect to an already-running container bridge:

```bash
docker run --rm -p 8765:8765 osliveworld-desktop:v1
python3 -m osliveworld run --backend http://127.0.0.1:8765 --agent scripted_oracle
```

### 3. Fast local headless check (no Docker daemon required)

```bash
python3 -m osliveworld run --backend local --agent scripted_oracle
python3 -m osliveworld run --backend local --agent always_wait
python3 -m pytest -q
```

### 4. Evaluate an OpenAI-compatible Live Model or Gemini Live + Helium

```bash
# OpenAI-compatible multimodal endpoint (e.g. vLLM serving a native audio-vision model)
python3 -m osliveworld run \
  --backend docker \
  --agent openai_compat \
  --base-url http://127.0.0.1:8000/v1 \
  --model your-live-model \
  --out runs/live_model.json

# Gemini Live (front) + Gemini Helium (back) reference adapter
GEMINI_API_KEY=... python3 -m osliveworld run \
  --backend docker \
  --agent gemini_live_helium \
  --out runs/gemini_live_helium.json
```

## Contributing New Tasks

1. Create `tasks/<track>/<task_id>/task.yaml` conforming to `schema/task.schema.json`.
2. Optionally place a 16kHz mono 16-bit PCM human recording at `tasks/<track>/<task_id>/audio/prompt.wav` (recommended for `prosody_and_noise` pairs).
3. Verify with `python3 -m osliveworld validate && python3 -m pytest -q`.

## License

Apache-2.0
