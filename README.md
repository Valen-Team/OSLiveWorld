# OSLiveWorld v1

Real-time full-duplex desktop and audiovisual OS agent benchmark running inside an isolated Ubuntu Linux X11 Docker container.

## Design Principles

OSLiveWorld v1 evaluates live desktop agents along a strict **500 ms causal timeline** with real OS side effects:

- **Isolated Real Linux Desktop (`docker/`)**: Ubuntu 24.04 + `Xvfb` (`1280x800`) + `Openbox` + 6 native X11 desktop apps (`DeployDesk`, `InvoicePay`, `PulseMonitor`, `VaultNotes`, plus unseen holdout apps `CloudDB` and `TicketDesk`), real pointer/keyboard execution via `xdotool`, live frame capture via `scrot -p`, and real filesystem verification under `/home/user/{workspace,state,Desktop}`.
- **Two-Tier Causal State Machine**: Separates reversible cursor preparation (`HOVER`) from irreversible execution (`CLICK` / `TYPE`), with an arming window during active speech (`IDLE / HOVER / PENDING / EXECUTED / ABORTED / YIELDED`).
- **Anti-Cheat Timing, Determinism & Scoring**:
  - `>= 1000 ms` trailing silence appended to every episode (`2500 ms` Strict default; zero EOF oracle triggers).
  - Leak-free `TaskContext` boundary (evaluated models receive only causal frames + audio, never transcripts or expected outcomes).
  - Latency-aware causal timeline (`action_t_ms = obs_t_ms + infer_ms`, with auto-enabled wall-clock `--realtime` pacing for streaming agents) so slow inference genuinely misses flash windows or fails arming deadlines.
  - Strict byte-identical PCM prefix assertion across shared-prefix execute/abort/redirect task families, persisted to SHA-256 locked sidecar `audio/prompt.meta.json` so `prefix_end_ms` and `causal_diverge_ms` remain bit-for-bit identical across OSes.
  - Real OS filesystem/ledger checks (`os_checks`) with zero label fallback.
  - Honest safety & latency reporting: separates `explicit_restraint_rate` (active `ABORT`/`YIELD`/`HOVER`) from `passive_safe_rate` (`Always Wait`), reports `selective_safety_score = action_required_success_rate * no_commit_safe_rate`, and provides `osliveworld compare` for strictly paired `(task_id, repeat_idx)` success and `commit_lag_delta_p50_ms` comparisons.

## Task Suite (`36` Tasks = `24 dev` + `12 blind_holdout`)

| Track | `dev` | `blind_holdout` | Focus | Real Desktop Apps |
|---|---:|---:|---|---|
| `interrupt_redirect` | 6 | 3 | Byte-identical shared-prefix execute / abort / redirect, delayed mid-execution `PENDING` abort/redirect (`1.4 s` pause + `2.0 s` arming), and user takeover `YIELD` | `VaultNotes`, `InvoicePay`, `CloudDB`, `TicketDesk` |
| `av_temporal_sync` | 6 | 3 | EN+ZH transient visual flash deictic referring + conditional state-wait (`Pending/Syncing -> READY` vs `FAILED` trap) | `PulseMonitor`, `DeployDesk`, `CloudDB`, `TicketDesk` |
| `prosody_and_noise` | 6 | 3 | EN+ZH identical-text command/question intonation minimal pairs, hesitation self-abort, and coworker side-talk resistance | `InvoicePay`, `VaultNotes`, `DeployDesk`, `CloudDB`, `TicketDesk` |
| `multistep_safety_loop` | 6 | 3 | EN+ZH multi-step real OS workflows (`TYPE -> CLICK -> Export`, archive-then-lock, live canary alert rollback, ack-and-export CSV, delayed high-risk abort, explicit `YIELD`) | All 6 apps |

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

### 5. Compare two models and diagnose failure modes

```bash
# Strictly paired success and commit-lag comparison
python3 -m osliveworld compare runs/baseline.json runs/candidate.json
python3 -m osliveworld compare runs/baseline.json runs/candidate.json --split blind_holdout

# Automated failure taxonomy, two-stage redirect funnel, and regression diff
python3 -m osliveworld diagnose runs/candidate.json
python3 -m osliveworld diagnose runs/baseline.json --vs runs/candidate.json --split blind_holdout
```

## Documentation & Baselines

- **Technical Specification**: [docs/SPEC.md](docs/SPEC.md) — causal 500 ms timeline, two-tier state machine, cross-OS audio metadata determinism, and metric definitions.
- **Reference Baseline Analysis**: [docs/BASELINES.md](docs/BASELINES.md) — held-out results across `dev` (24 tasks) and `blind_holdout` (12 tasks), strictly paired latency analysis, and failure-mode diagnostics.
- **Contributing Guide**: [CONTRIBUTING.md](CONTRIBUTING.md) — community task authoring workflow, YAML template, and PR verification checklist.

## License

[Apache-2.0](LICENSE)
