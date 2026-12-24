"""Medición de sonoridad ITU-R BS.1770-4 (pyloudnorm) y pico verdadero x4 (dBTP)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from scipy.signal import resample_poly

from . import TARGET_SAMPLE_RATE
from .ffmpeg_utils import FFmpegBinaries, decode_to_float32, probe_audio


@dataclass(frozen=True)
class LoudnessMetrics:
    integrated_lufs: float
    true_peak_dbtp: float


_TRUE_PEAK_CHUNK_SAMPLES = TARGET_SAMPLE_RATE * 30  # 30 s por bloque (~90 MB en x4)
_TRUE_PEAK_PAD_SAMPLES = 256  # >25x el soporte del filtro FIR polifase


def measure_true_peak_dbtp(audio: np.ndarray, oversample: int = 4) -> float:
    """Calcula el pico verdadero (dBTP) sobremuestreando x4 según ITU-R BS.1770-4."""
    if audio.size == 0:
        return float("-inf")

    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, np.newaxis]

    n_samples = data.shape[0]
    if n_samples <= _TRUE_PEAK_CHUNK_SAMPLES:
        upsampled = resample_poly(data, up=oversample, down=1, axis=0)
        peak = float(np.max(np.abs(upsampled)))
    else:
        peak = 0.0
        for start in range(0, n_samples, _TRUE_PEAK_CHUNK_SAMPLES):
            end = min(n_samples, start + _TRUE_PEAK_CHUNK_SAMPLES)
            ext_start = max(0, start - _TRUE_PEAK_PAD_SAMPLES)
            ext_end = min(n_samples, end + _TRUE_PEAK_PAD_SAMPLES)
            upsampled = resample_poly(data[ext_start:ext_end], up=oversample, down=1, axis=0)
            left_trim = (start - ext_start) * oversample
            valid_len = (end - start) * oversample
            core = upsampled[left_trim : left_trim + valid_len]
            chunk_peak = float(np.max(np.abs(core)))
            if chunk_peak > peak:
                peak = chunk_peak

    if peak <= 1e-12:
        return float("-inf")
    return 20.0 * math.log10(peak)


def measure_array(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> LoudnessMetrics:
    """Mide LUFS integrado (pyloudnorm) y pico verdadero (dBTP) sobre un array PCM."""
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 2 and data.shape[1] == 1:
        lufs_input = data[:, 0]
    else:
        lufs_input = data

    # pyloudnorm requiere al menos 0.4 s (tamaño de bloque BS.1770)
    min_samples = int(0.4 * sample_rate)
    if lufs_input.shape[0] < min_samples:
        pad_len = min_samples - lufs_input.shape[0]
        if lufs_input.ndim == 1:
            lufs_input = np.pad(lufs_input, (0, pad_len))
        else:
            lufs_input = np.pad(lufs_input, ((0, pad_len), (0, 0)))

    meter = pyln.Meter(sample_rate)
    lufs = float(meter.integrated_loudness(lufs_input))
    true_peak = measure_true_peak_dbtp(data, oversample=4)
    return LoudnessMetrics(integrated_lufs=lufs, true_peak_dbtp=true_peak)


def measure_file(path: Path, binaries: FFmpegBinaries) -> LoudnessMetrics:
    """Decodifica el archivo a 48 kHz float32 y mide LUFS integrado y dBTP."""
    info = probe_audio(path, binaries.ffprobe)
    audio, sr = decode_to_float32(path, binaries.ffmpeg, channels=info.channels)
    return measure_array(audio, sample_rate=sr)
