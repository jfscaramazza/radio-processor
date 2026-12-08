"""Generador de vista previa A/B de 15 segundos con sonoridad igualada."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from . import TARGET_SAMPLE_RATE
from .config import Preset
from .dsp_engine import process_audio_chain
from .ffmpeg_utils import FFmpegBinaries, decode_to_float32, find_ffmpeg_binaries, probe_audio
from .metering import measure_array


@dataclass(frozen=True)
class PreviewPair:
    before_wav: Path
    after_wav: Path
    start_s: float
    duration_s: float
    matched_lufs: float
    original_lufs: float
    processed_lufs: float
    before_peaks: tuple[float, ...] = ()
    after_peaks: tuple[float, ...] = ()


def _compute_waveform_peaks(audio: np.ndarray, num_bins: int = 220) -> tuple[float, ...]:
    """Calcula la envolvente de picos (0.0 a 1.0) en N bloques para dibujar la onda."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        mono = np.max(np.abs(arr), axis=1)
    else:
        mono = np.abs(arr)
    if mono.size == 0:
        return tuple([0.0] * num_bins)
    step = max(1, mono.size // num_bins)
    usable = (mono.size // step) * step
    blocks = mono[:usable].reshape(-1, step)
    peaks = np.max(blocks, axis=1)[:num_bins]
    return tuple(float(min(1.0, p)) for p in peaks)


def _to_pcm16(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)


def generate_ab_preview(
    input_path: Path,
    preset: Preset,
    preview_dir: Path,
    duration_s: float = 15.0,
    binaries: FFmpegBinaries | None = None,
) -> PreviewPair:
    """Genera 2 archivos WAV de 15 s (Antes y Después) igualados exactamente en LUFS.

    Permite comparar el timbre y la dinámica sin que el cambio de volumen engañe al oído.
    """
    ffmpeg_bins = binaries or find_ffmpeg_binaries()
    info = probe_audio(input_path, ffmpeg_bins.ffprobe)

    # Elegir un tramo representativo (evitar silencios de entrada cuando la canción es larga)
    if info.duration > duration_s + 20.0:
        start_s = min(30.0, info.duration * 0.25)
    elif info.duration > duration_s + 4.0:
        start_s = (info.duration - duration_s) * 0.5
    else:
        start_s = 0.0

    raw, sr = decode_to_float32(
        input_path,
        ffmpeg_bins.ffmpeg,
        channels=info.channels,
        sample_rate=TARGET_SAMPLE_RATE,
        start_s=start_s,
        duration_s=duration_s,
    )

    before_metrics = measure_array(raw, sample_rate=sr)
    if not math.isfinite(before_metrics.integrated_lufs):
        # Si el tramo elegido resultó ser silencio, intentar desde el inicio
        start_s = 0.0
        raw, sr = decode_to_float32(
            input_path,
            ffmpeg_bins.ffmpeg,
            channels=info.channels,
            sample_rate=TARGET_SAMPLE_RATE,
            start_s=0.0,
            duration_s=duration_s,
        )
        before_metrics = measure_array(raw, sample_rate=sr)
        if not math.isfinite(before_metrics.integrated_lufs):
            raise ValueError("El fragmento seleccionado es silencio puro.")

    processed_f32, _ = process_audio_chain(raw, preset=preset, sample_rate=sr)
    after_metrics = measure_array(processed_f32, sample_rate=sr)

    # Igualar ambos clips al mismo LUFS integrado con margen de seguridad para no recortar
    raw_f64 = raw.astype(np.float64)
    proc_f64 = processed_f32.astype(np.float64)

    gain_before_to_after = math.pow(
        10.0, (after_metrics.integrated_lufs - before_metrics.integrated_lufs) / 20.0
    )
    raw_matched = raw_f64 * gain_before_to_after
    proc_matched = proc_f64

    max_peak = max(
        float(np.max(np.abs(raw_matched))),
        float(np.max(np.abs(proc_matched))),
        1e-12,
    )
    safe_ceiling_lin = math.pow(10.0, -1.0 / 20.0)  # -1.0 dBFS de margen seguro
    common_trim = safe_ceiling_lin / max_peak if max_peak > safe_ceiling_lin else 1.0

    raw_matched *= common_trim
    proc_matched *= common_trim
    matched_lufs = after_metrics.integrated_lufs + (20.0 * math.log10(common_trim))

    preview_dir.mkdir(parents=True, exist_ok=True)
    before_wav = preview_dir / "preview_antes.wav"
    after_wav = preview_dir / "preview_despues.wav"
    wavfile.write(before_wav, sr, _to_pcm16(raw_matched))
    wavfile.write(after_wav, sr, _to_pcm16(proc_matched))

    actual_dur = raw.shape[0] / float(sr)
    return PreviewPair(
        before_wav=before_wav,
        after_wav=after_wav,
        start_s=start_s,
        duration_s=actual_dur,
        matched_lufs=matched_lufs,
        original_lufs=before_metrics.integrated_lufs,
        processed_lufs=after_metrics.integrated_lufs,
        before_peaks=_compute_waveform_peaks(raw_matched),
        after_peaks=_compute_waveform_peaks(proc_matched),
    )
