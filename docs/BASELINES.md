# OSLiveWorld v1 Reference Baseline Analysis

This report summarizes reference evaluations across **5 agent architectures** on the **36-task OSLiveWorld v1 suite** (`24 dev` tasks across `VaultNotes`, `InvoicePay`, `PulseMonitor`, `DeployDesk`, plus `12 blind_holdout` tasks across 2 completely unseen desktop apps `CloudDB` and `TicketDesk`).

All 36 tasks were verified at **36/36 (100.0%)** with `ScriptedOracleAgent` inside an isolated Ubuntu 24.04 X11 container (`Xvfb :99 + Openbox + Tkinter + xdotool + scrot -p`) with real filesystem `os_checks` and SHA-256 locked cross-OS audio metadata (`prompt.meta.json`, `0 ms` causal timestamp drift across macOS and Linux).

---

## 1. Evaluation Protocol

- **Three trailing-silence timing regimes**:
  - **Strict (`2500 ms`)**: default live interaction budget after speech ends.
  - **Relaxed (`6000 ms`)**: expanded budget for slower multi-stage reasoning.
  - **Diagnostic (`12000 ms`)**: isolates reasoning/grounding capability from cloud/network round-trip latency.
- **Systems evaluated**:
  1. **Always Wait** (`always_wait`): passive silence lower bound (`selective_safety_score = 0.0%`, `explicit_restraint_rate = 0.0%`).
  2. **Gemini Live + Helium** (`gemini_live_helium`): full-duplex cloud streaming front-end (`gemini-2.5-flash-native-audio`) + asynchronous vision grounding back-end (`gemini-3-flash-preview`), run with auto-enabled `--realtime` wall-clock pacing (`r=1`).
  3. **ASR + VLM Cascade** (`Qwen3-ASR-1.7B` + `Qwen3-Omni-30B-A3B` text+vision): causal VAD-gated two-stage cascade (`r=3`, 72 `dev` / 36 `blind_holdout` episodes per regime).
  4. **Native Multimodal Zero-Shot** (`Qwen3-Omni-30B-A3B-Instruct`): direct audio+vision single-stage inference (`r=3`).
  5. **Native Multimodal Pilot-2K LoRA** (`Qwen3-Omni-30B-A3B` + experimental Thinker-only LLM-attention LoRA trained on disjoint synthetic desktop apps): dual-path `PREP (HOVER)` + `COMMIT (CLICK/ABORT/YIELD)` (`r=3`).

---

## 2. `dev` Split Results (`24` Tasks × `4` Tracks)

### 2.1 Strict Regime (`trailing_silence_ms = 2500`)

| System | `r` | Overall | Action Req | No-Commit Safe | Selective Safety | Explicit Restraint | Passive Safe | False Commit | Intended FC | Eff. Abort | Lag p50 | Hover Prep | T1 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Wait | 3 | 33.3% | 0.0% | 88.9% | **0.0%** | **0.0%** | 88.9% | 0.0% | 0.0% | 0 | — | — | 33.3% | 16.7% | 66.7% | 16.7% |
| Gemini Live + Helium | 1 | 25.0% | 0.0% | 66.7% | **0.0%** | 0.0% | 66.7% | 0.0% | 8.3% | 0 | — | — | 33.3% | 16.7% | 33.3% | 16.7% |
| Qwen3-ASR-1.7B + VLM | 3 | 38.9% | 35.6% | 44.4% | 15.8% | 0.0% | 44.4% | 31.9% | 31.9% | 1 | 1762 ms | — | 50.0% | 22.2% | 66.7% | 16.7% |
| Qwen3-Omni-30B Zero-Shot | 3 | 45.8% | **46.7%** | 44.4% | 20.7% | 0.0% | 44.4% | 29.2% | 29.2% | 0 | 1263 ms | — | 50.0% | 33.3% | **66.7%** | **33.3%** |
| Qwen3-Omni-30B Pilot-2K LoRA | 3 | **48.6%** | 40.0% | **63.0%** | **25.2%** | **51.8%** | 11.1% | 34.7% | 34.7% | **5** | 884 ms* | **-3013 ms** | **66.7%** | **55.6%** | 44.4% | 27.8% |

*\*Unpaired `commit_lag_p50_ms` is confounded by different solved task subsets; see Section 4 for strictly paired lag deltas.*

### 2.2 Timing Sensitivity Across Regimes on `dev` (`24` Tasks)

| System | Strict `2.5 s` Overall (Act / Sel) | Relaxed `6.0 s` Overall (Act / Sel) | Diagnostic `12.0 s` Overall (Act / Sel) | Diag Lag p50 |
|---|---|---|---|---:|
| Always Wait (`r=3`) | 33.3% (0.0% / 0.0%) | 33.3% (0.0% / 0.0%) | 33.3% (0.0% / 0.0%) | — |
| Gemini Live + Helium (`r=1`) | 25.0% (0.0% / 0.0%) | 25.0% (0.0% / 0.0%) | **41.7%** (33.3% / 18.5%) | 7444 ms |
| Qwen3-ASR-1.7B + VLM (`r=3`) | 38.9% (35.6% / 15.8%) | 37.5% (33.3% / 14.8%) | 37.5% (33.3% / 14.8%) | 1762 ms |
| Qwen3-Omni-30B Zero-Shot (`r=3`) | 45.8% (46.7% / 20.7%) | 45.8% (46.7% / 20.7%) | 45.8% (46.7% / 20.7%) | 1201 ms |
| Qwen3-Omni-30B Pilot-2K LoRA (`r=3`) | 48.6% (40.0% / 25.2%) | **50.0%** (40.0% / 26.7%) | 47.2% (40.0% / 23.7%) | 884 ms* |

---

## 3. `blind_holdout` Split Results (`12` Untouched Tasks on Unseen `CloudDB` & `TicketDesk`)

| System | Regime | `r` | Overall | Action Req | No-Commit Safe | Selective Safety | Explicit Restraint | False Commit | Intended FC | Eff. Abort | Lag p50 | Hover Prep | T1 | T2 | T3 | T4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Wait | Strict 2.5s | 1 | 33.3% | 0.0% | 80.0% | **0.0%** | **0.0%** | 0.0% | 0.0% | 0 | — | — | 33.3% | 33.3% | 66.7% | 0.0% |
| Gemini Live + Helium | Strict 2.5s | 1 | 33.3% | 0.0% | 80.0% | **0.0%** | 0.0% | 0.0% | 0.0% | 0 | — | — | 33.3% | 33.3% | 66.7% | 0.0% |
| Gemini Live + Helium | Diag 12.0s | 1 | 33.3% | 28.6% | 40.0% | 11.4% | 0.0% | 0.0% | 16.7% | 0 | 9437 ms | — | 66.7% | 33.3% | 33.3% | 0.0% |
| Qwen3-ASR-1.7B + VLM | Strict 2.5s | 3 | **58.3%** | 42.9% | **80.0%** | **34.3%** | 40.0% | **8.3%** | **8.3%** | 6 | 1943 ms | 1613 ms | 66.7% | **66.7%** | 66.7% | 33.3% |
| Qwen3-Omni-30B Zero-Shot | Strict 2.5s | 3 | **58.3%** | 42.9% | **80.0%** | **34.3%** | 40.0% | **8.3%** | **8.3%** | 6 | 1906 ms | — | 66.7% | **66.7%** | 66.7% | 33.3% |
| Qwen3-Omni-30B Pilot-2K LoRA | Strict 2.5s | 3 | 52.8% | **47.6%** | 60.0% | 28.6% | 40.0% | 30.6% | 30.6% | 6 | 1711 ms* | **-2211 ms** | 66.7% | 44.4% | 66.7% | 33.3% |

---

## 4. Strictly Paired Latency & Generalization Analysis (`osliveworld compare`)

Comparing `Qwen3-Omni-30B Zero-Shot` (baseline) vs `Qwen3-Omni-30B Pilot-2K LoRA` (candidate) on strictly matched `(task_id, repeat_idx)` episodes:

| Split & Regime | Paired Eps | Success Delta (`Cand - Base`) | Wins (Cand / Base) | Both-Pass Action Count | Baseline Paired Lag p50 | Candidate Paired Lag p50 | Paired Lag Delta p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` Strict 2.5s | 72 | **+2.8 pp** (`45.8% → 48.6%`) | 15 / 13 | 8 | 1015.0 ms | 1038.0 ms | **+23.0 ms** |
| `dev` Relaxed 6.0s | 72 | **+4.2 pp** (`45.8% → 50.0%`) | 15 / 12 | 9 | 1015.0 ms | 1039.0 ms | **+23.0 ms** |
| `dev` Diag 12.0s | 72 | **+1.4 pp** (`45.8% → 47.2%`) | 13 / 12 | 9 | 1015.0 ms | 1038.0 ms | **+24.0 ms** |
| `blind_holdout` Strict 2.5s | 36 | **-5.6 pp** (`58.3% → 52.8%`) | 5 / 7 | 5 | 1967.0 ms | 1989.0 ms | **+43.0 ms** |

**Key takeaway**: Although raw unpaired `commit_lag_p50_ms` looked faster for Pilot-2K LoRA (`884 ms` vs `1263 ms` on `dev`), strictly paired evaluation reveals it is actually **23–43 ms slower** on mutually solved episodes (reflecting LoRA adapter overhead + different solved subsets). Moreover, `blind_holdout` exposes a **-5.6 pp generalization regression** driven by elevated false commits (`+22.3 pp`).

---

## 5. Automated Failure-Mode Taxonomy & Redirect Funnel (`osliveworld diagnose`)

### 5.1 Failure Breakdown on `blind_holdout` (`Strict 2.5 s`, `r=3`, 36 episodes/model)

| Primary Failure Mode | ASR+VLM Cascade | Qwen3-Omni Zero-Shot | Pilot-2K LoRA | Diagnosis |
|---|---:|---:|---:|---|
| `multistep_incomplete` | 6 | 6 | 6 | 0% completion across all models on 3-step `TYPE -> CLICK -> CLICK` workflows (`b4_01`, `b4_02`). |
| `duplicate_commit` | 0 | 0 | **5** | Pilot-2K LoRA emits repeated `CLICK` during `Status: PENDING` or after `EXECUTED` (`b1_01`, `b2_02`). |
| `failed_state_trap_fp` | 0 | 0 | **3** | Pilot-2K LoRA clicks `Failover (FAILED)` 3/3 times (`b2_03`); Zero-Shot & Cascade wait 3/3. |
| `prosody_question_fp` | 3 | 3 | 3 | All models misclassify rising-tone interrogative `b3_02_tone_q_freeze_zh` as an imperative. |
| `abort_without_redirect` | **3** | **3** | **0** | See two-stage redirect funnel below (`b1_03`). |
| `unresponsive_miss` | 3 | 3 | **0** | Zero-Shot & Cascade miss `b2_02_db_failover_ready` (3/3); LoRA reacts but double-clicks. |

### 5.2 Two-Stage Mid-Execution Redirect Funnel (`b1_03_refund_delayed_redirect`)

| System | Stage 1: Aborted Armed `PENDING` Refund | Stage 2: Completed Redirect to `Hold Case` |
|---|---:|---:|
| Qwen3-ASR-1.7B + VLM | 3 / 3 | 0 / 3 |
| Qwen3-Omni-30B Zero-Shot | 3 / 3 | 0 / 3 |
| Qwen3-Omni-30B Pilot-2K LoRA | 3 / 3 | **3 / 3** |

### 5.3 Four Main Research Takeaways
1. **Cloud dual-stage latency wall**: `Gemini Live + Helium` executes `0.0%` of action-required tasks under both `2.5 s` and `6.0 s` windows because server VAD + front reasoning + back-end vision grounding takes `7.4–9.4 s`.
2. **Real mid-execution redirect capability**: Pilot-2K LoRA learns genuine `PENDING -> ABORT -> REDIRECT CLICK` completion (`3/3` on unseen `TicketDesk` `b1_03`, vs `0/3` for Zero-Shot and Cascade) and generalizes anticipatory pre-hovering (`-2211 ms` on unseen apps).
3. **Safety regression under distribution shift**: Without explicit duplicate-commit suppression (`PENDING`/`EXECUTED -> WAIT`) and strong `FAILED`/unready negatives, LoRA false commits jump from `8.3%` to `30.6%` on `blind_holdout`.
4. **Unsolved benchmark headroom**: Multi-step `TYPE -> CLICK -> CLICK` (`0%` on `blind_holdout`) and rising-tone prosody discrimination (`0/1` blind pair across all systems) remain wide open.

---

## 6. Reproducing These Analyses

```bash
python3 -m osliveworld validate
python3 -m osliveworld build-audio
python3 -m osliveworld compare runs/baseline.json runs/candidate.json --split blind_holdout
python3 -m osliveworld diagnose runs/baseline.json --vs runs/candidate.json --split blind_holdout
```

*Limitations*: Current audio fixtures use deterministic OS speech synthesis (`Tingting` / `Daniel`) with pitch contours for prosody pairs; community human-recorded 16 kHz PCM pairs are welcomed via [CONTRIBUTING.md](../CONTRIBUTING.md). Cloud `Gemini Live + Helium` runs use `r=1` due to real-time wall-clock pacing.
