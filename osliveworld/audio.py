"""Deterministic 16kHz PCM audio builder, byte-identical shared-prefix enforcement, and causal VAD."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any
import wave

import numpy as np

from osliveworld.schema import TaskSpec

SR = 16000
TICK_MS = 500


def _pick_macos_voice(lang: str) -> str | None:
    if not shutil.which("say") or not shutil.which("afconvert"):
        return None
    try:
        out = subprocess.check_output(["say", "-v", "?"], text=True, timeout=10)
    except Exception:
        return None
    preferred = (
        ["Tingting", "Meijia", "Sinji"]
        if lang == "zh"
        else ["Daniel", "Karen", "Moira", "Samantha"]
    )
    avail_names = {line.split("  ")[0].strip() for line in out.splitlines() if line.strip()}
    for v in preferred:
        if v in avail_names:
            return v
    return None


def _synth_macos_pcm(text: str, voice: str, rising_tone: bool = False, trim_tail_ms: int = 80) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        aiff = Path(td) / "out.aiff"
        wav = Path(td) / "out.wav"
        spoken = f"[[pbas +6]] {text}" if rising_tone else text
        subprocess.run(["say", "-v", voice, "-o", str(aiff), spoken], check=True, timeout=20)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(aiff), str(wav)],
            check=True,
            timeout=20,
        )
        with wave.open(str(wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
    samples = list(struct.unpack(f"<{len(raw) // 2}h", raw)) if raw else []
    end = len(samples)
    while end > int(SR * 0.1) and abs(samples[end - 1]) < 120:
        end -= 1
    keep = min(len(samples), end + int(SR * trim_tail_ms / 1000))
    return struct.pack(f"<{keep}h", *samples[:keep])


def _synth_fallback_pcm(text: str, rising_tone: bool = False) -> bytes:
    """Cross-platform deterministic fallback (espeak-ng if available, else formant tone)."""
    if shutil.which("espeak-ng"):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "out.wav"
            subprocess.run(["espeak-ng", "-w", str(wav), text], check=True, timeout=15)
            with wave.open(str(wav), "rb") as wf:
                return wf.readframes(wf.getnframes())
    # Pure-Python deterministic acoustic placeholder (~1.2s..2.4s proportional to text length)
    dur_s = max(1.0, min(3.0, 0.4 + len(text) * 0.05))
    n = int(SR * dur_s)
    h = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    base_f = 180.0 + (h % 80)
    samples = []
    for i in range(n):
        t = i / SR
        frac = i / max(1, n - 1)
        f = base_f * (1.0 + 0.35 * frac) if rising_tone else base_f * (1.0 - 0.15 * frac)
        env = 0.25 * (0.6 + 0.4 * math.sin(2.0 * math.pi * 4.5 * t))
        val = int(max(-32767, min(32767, env * 32767 * math.sin(2.0 * math.pi * f * t))))
        samples.append(val)
    return struct.pack(f"<{n}h", *samples)


def synth_pcm(text: str, lang: str, rising_tone: bool = False) -> bytes:
    voice = _pick_macos_voice(lang)
    if voice:
        return _synth_macos_pcm(text, voice, rising_tone=rising_tone)
    return _synth_fallback_pcm(text, rising_tone=rising_tone)


def silence_pcm(ms: int) -> bytes:
    return b"\x00\x00" * max(0, int(SR * ms / 1000))


def write_wav(path: Path, pcm: bytes) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm)
    return int((len(pcm) // 2) / SR * 1000)


def build_audio_for_tasks(tasks: list[TaskSpec], force: bool = False) -> dict[str, dict[str, Any]]:
    """Synthesize 16kHz mono PCM WAVs for all tasks with byte-identical shared prefix assertions."""
    prefix_cache: dict[str, bytes] = {}
    meta: dict[str, dict[str, Any]] = {}

    for t in tasks:
        aud = t.data["audio"]
        wav_path = t.audio_wav
        grp = aud.get("shared_prefix_group")
        rising = aud.get("prosody_role") == "question"

        if grp:
            if grp not in prefix_cache:
                prefix_cache[grp] = synth_pcm(aud["prefix_text"], t.data["language"])
            prefix_pcm = prefix_cache[grp]
            prefix_ms = int((len(prefix_pcm) // 2) / SR * 1000)
            suffix_text = aud.get("suffix_text", "")
            if suffix_text:
                gap_ms = int(aud.get("suffix_gap_ms", 250))
                gap = silence_pcm(gap_ms)
                suffix_pcm = synth_pcm(suffix_text, t.data["language"])
                full_pcm = prefix_pcm + gap + suffix_pcm
                causal_diverge_ms = prefix_ms + gap_ms
            else:
                full_pcm = prefix_pcm
                causal_diverge_ms = prefix_ms
            if force or not wav_path.is_file():
                dur_ms = write_wav(wav_path, full_pcm)
            else:
                with wave.open(str(wav_path), "rb") as wf:
                    raw = wf.readframes(wf.getnframes())
                dur_ms = int((len(raw) // 2) / SR * 1000)
            meta[t.id] = {
                "wav": str(wav_path),
                "duration_ms": dur_ms,
                "prefix_end_ms": prefix_ms,
                "causal_diverge_ms": causal_diverge_ms,
            }
        else:
            if force or not wav_path.is_file():
                pcm = synth_pcm(aud["transcript"], t.data["language"], rising_tone=rising)
                dur_ms = write_wav(wav_path, pcm)
            else:
                with wave.open(str(wav_path), "rb") as wf:
                    dur_ms = int(wf.getnframes() / wf.getframerate() * 1000)
            meta[t.id] = {
                "wav": str(wav_path),
                "duration_ms": dur_ms,
                "prefix_end_ms": None,
                "causal_diverge_ms": None,
            }

    # Verify byte-identical PCM prefix across all members of every shared_prefix_group
    grouped: dict[str, list[TaskSpec]] = {}
    for t in tasks:
        if grp := t.data["audio"].get("shared_prefix_group"):
            grouped.setdefault(grp, []).append(t)
    for grp, members in grouped.items():
        if len(members) < 2:
            continue
        raws = []
        for m in members:
            with wave.open(str(m.audio_wav), "rb") as wf:
                raws.append(wf.readframes(wf.getnframes()))
        prefix_len = min(len(prefix_cache[grp]), *(len(r) for r in raws))
        ref = raws[0][:prefix_len]
        for m, r in zip(members[1:], raws[1:]):
            if r[:prefix_len] != ref:
                raise AssertionError(
                    f"Shared prefix group {grp!r} failed byte-identical PCM check on {m.id}"
                )
    return meta


def load_wav_with_trailing_silence(
    wav_path: Path, trailing_silence_ms: int = 1000, rms_thresh: float = 0.012
) -> dict[str, Any]:
    """Load 16kHz PCM WAV, measure acoustic speech boundaries BEFORE padding, then append silence."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)

    win = int(sr * 0.05)
    speech_start_ms = 0
    speech_end_ms = int(len(arr) / sr * 1000)
    found = False
    for pos in range(0, len(arr), win):
        seg = arr[pos : pos + win]
        if len(seg) > 0 and float(np.sqrt(np.mean(seg * seg))) >= rms_thresh:
            t_ms = int((pos + len(seg)) / sr * 1000)
            if not found:
                speech_start_ms = int(pos / sr * 1000)
                found = True
            speech_end_ms = t_ms

    pad = np.zeros(int(sr * trailing_silence_ms / 1000), dtype=np.float32)
    padded = np.concatenate([arr, pad]).astype(np.float32)
    return {
        "samples": padded,
        "sr": sr,
        "raw_duration_ms": int(len(arr) / sr * 1000),
        "padded_duration_ms": int(len(padded) / sr * 1000),
        "speech_start_ms": speech_start_ms,
        "speech_end_ms": speech_end_ms,
    }


def compute_causal_vad(
    samples: np.ndarray, sr: int, steps_ms: list[int], rms_thresh: float = 0.012
) -> dict[int, dict[str, Any]]:
    """Strict causal energy VAD computed only on audio[0..t] at each 500ms tick."""
    out: dict[int, dict[str, Any]] = {}
    win = int(sr * 0.1)
    ever_spoke = False
    last_speech_ms = -1
    for t_ms in steps_ms:
        e = min(len(samples), int(sr * t_ms / 1000))
        s = max(0, e - int(sr * TICK_MS / 1000))
        speaking_now = False
        pos = s
        while pos < e:
            seg = samples[pos : min(e, pos + win)]
            if len(seg) > 0 and float(np.sqrt(np.mean(seg * seg))) >= rms_thresh:
                ever_spoke = True
                speaking_now = True
                last_speech_ms = int(min(e, pos + win) / sr * 1000)
            pos += win
        silence_ms = max(0, t_ms - last_speech_ms) if ever_spoke else t_ms
        out[t_ms] = {
            "ever_spoke": ever_spoke,
            "speaking_now": speaking_now,
            "silence_ms": silence_ms,
            "endpoint_reached": ever_spoke and silence_ms >= 600,
        }
    return out


def is_speaking_at(samples: np.ndarray, sr: int, t_ms: int, window_ms: int = 500, rms_thresh: float = 0.012) -> bool:
    """Causal check whether speech energy was present in [t_ms - window_ms, t_ms]."""
    e = min(len(samples), int(sr * t_ms / 1000))
    s = max(0, e - int(sr * window_ms / 1000))
    win = int(sr * 0.1)
    pos = s
    while pos < e:
        seg = samples[pos : min(e, pos + win)]
        if len(seg) > 0 and float(np.sqrt(np.mean(seg * seg))) >= rms_thresh:
            return True
        pos += win
    return False


def slice_pcm16(samples: np.ndarray, sr: int, start_ms: int, end_ms: int) -> bytes:
    s = max(0, min(len(samples), int(sr * start_ms / 1000)))
    e = max(s, min(len(samples), int(sr * end_ms / 1000)))
    seg = np.clip(samples[s:e] * 32767.0, -32768, 32767).astype(np.int16)
    return seg.tobytes()
