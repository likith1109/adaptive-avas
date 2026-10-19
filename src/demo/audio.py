"""
Warning-tone synthesis for the AVAS demo.

Why a WAV in memory + `st.audio` (Viva Explanation):
----------------------------------------------------
Streamlit runs Python on the server, but sound has to come out of the *browser*. Libraries
like `sounddevice` play through the audio device of the machine running Python, which is not
controllable from the page and breaks if the app is opened from another machine. So we
synthesize the tone with NumPy, wrap it as a 16-bit PCM WAV in a `BytesIO`, and hand the bytes
to `st.audio`, which renders an HTML <audio> element in the browser.

Tone model:
-----------
  - Pitch: the predicted frequency (Hz) plus 2nd and 3rd harmonics at lower weights (a mixture
    of sine waves gives a richer, more AVAS-like timbre than a pure sine).
  - Loudness: predicted dB SPL is mapped linearly onto a relative amplitude. This is NOT a
    calibrated sound level; real loudness depends on the listener's speaker volume.
  - Repetition: a square on/off gate at the predicted repetition rate (beeps per second),
    with short fades to avoid clicks. The clip length is a whole number of beep cycles and the
    fade is circular, so looping the clip is seamless.
"""

from __future__ import annotations

import io
import wave
from typing import Any, Dict

import numpy as np


def volume_db_to_amplitude(volume_db: float, tone_cfg: Dict[str, Any]) -> float:
    """Map predicted dB SPL linearly onto a relative amplitude in [amplitude_min, amplitude_max]."""
    db_lo = float(tone_cfg["volume_db_min"])
    db_hi = float(tone_cfg["volume_db_max"])
    a_lo = float(tone_cfg["amplitude_min"])
    a_hi = float(tone_cfg["amplitude_max"])
    frac = float(np.clip((volume_db - db_lo) / (db_hi - db_lo), 0.0, 1.0))
    return a_lo + (a_hi - a_lo) * frac


def synthesize_warning_samples(
    pitch_hz: float,
    volume_db: float,
    repetition_rate_hz: float,
    tone_cfg: Dict[str, Any],
) -> np.ndarray:
    """Return float samples in [-1, 1] for one loopable beeping warning clip."""
    sr = int(tone_cfg["sample_rate"])
    p_lo, p_hi = [float(v) for v in tone_cfg["pitch_clip_hz"]]
    pitch = float(np.clip(pitch_hz, p_lo, p_hi))
    rep = max(float(repetition_rate_hz), 1.0)

    # Whole number of beep cycles so the clip loops without a seam
    n_cycles = max(1, int(round(rep * float(tone_cfg["target_duration_s"]))))
    n = int(round((n_cycles / rep) * sr))
    t = np.arange(n) / sr

    # Sine-wave mixture: fundamental + harmonics (skip any above Nyquist)
    weights = [float(w) for w in tone_cfg["harmonic_weights"]]
    tone = np.zeros(n, dtype=np.float64)
    used = 0.0
    for k, w in enumerate(weights, start=1):
        if k * pitch < sr / 2:
            tone += w * np.sin(2.0 * np.pi * k * pitch * t)
            used += w
    tone /= max(used, 1e-9)

    # Square on/off gate at the repetition rate, smoothed circularly (seamless loop)
    duty = float(tone_cfg["beep_duty_cycle"])
    gate = (((t * rep) % 1.0) < duty).astype(np.float64)
    k = max(1, int(sr * float(tone_cfg["fade_ms"]) / 1000.0))
    kernel = np.ones(k) / k
    padded = np.pad(gate, (k, k), mode="wrap")
    gate = np.convolve(padded, kernel, mode="same")[k:-k]

    amp = volume_db_to_amplitude(volume_db, tone_cfg)
    return np.clip(amp * gate * tone, -1.0, 1.0)


def synthesize_warning_wav(
    pitch_hz: float,
    volume_db: float,
    repetition_rate_hz: float,
    tone_cfg: Dict[str, Any],
) -> bytes:
    """Synthesize the warning clip and return it as 16-bit mono PCM WAV bytes."""
    samples = synthesize_warning_samples(pitch_hz, volume_db, repetition_rate_hz, tone_cfg)
    pcm = (samples * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(tone_cfg["sample_rate"]))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
