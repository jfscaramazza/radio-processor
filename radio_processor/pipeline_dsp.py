"""Pipeline de archivos Fase 2: FFmpeg decode -> Motor DSP NumPy/SciPy -> FFmpeg encode."""

from __future__ import annotations

import contextlib
import gc
import math
import tempfile
import threading
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.io import wavfile

from . import (
    LOUDNESS_TOLERANCE_LU,
    MAX_FILE_DURATION_S,
    MAX_FILE_SIZE_MB,
    TARGET_SAMPLE_RATE,
)
from .config import FileResult, Preset
from .dsp_engine import apply_true_peak_limiter, process_audio_chain
from .ffmpeg_utils import FFmpegBinaries, decode_to_float32, probe_audio
from .metadata import extract_metadata, is_already_processed, write_metadata
from .metering import measure_array, measure_file
from .pipeline_ffmpeg import _LOSSY_EXTENSIONS, _encode_from_wav, build_output_path


_LONG_FILE_THRESHOLD_S = 900.0  # >15 min: serializar DSP para cuidar la RAM en lotes
_LONG_FILE_DSP_LOCK = threading.Lock()


def _write_temp_float_wav(wav_path: Path, audio_f32: np.ndarray, sample_rate: int) -> None:
    data = np.asarray(audio_f32, dtype=np.float32)
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]
    wavfile.write(wav_path, sample_rate, data)


def process_file_phase2(
    input_path: Path,
    input_root: Path,
    output_root: Path,
    preset: Preset,
    output_format: str,
    add_suffix: bool,
    suffix: str,
    binaries: FFmpegBinaries,
    on_stage: Callable[[int, str], None] | None = None,
) -> FileResult:
    """Procesa un archivo con la cadena completa de Fase 2 (NumPy/SciPy + verificación final)."""
    def _report(pct: int, stage: str) -> None:
        if on_stage:
            on_stage(pct, stage)

    _report(5, "Inspeccionando")
    try:
        size_mb = input_path.stat().st_size / (1024.0 * 1024.0)
        if size_mb > MAX_FILE_SIZE_MB:
            return FileResult(
                input_path=input_path,
                output_path=None,
                status="error",
                message=(
                    f"Archivo demasiado grande ({size_mb:.0f} MB > {MAX_FILE_SIZE_MB:.0f} MB). "
                    "Omitido para evitar saturar la memoria."
                ),
            )
        info = probe_audio(input_path, binaries.ffprobe)
    except Exception as exc:
        return FileResult(
            input_path=input_path,
            output_path=None,
            status="error",
            message=f"No se pudo inspeccionar el archivo: {exc}",
        )

    if info.duration > MAX_FILE_DURATION_S:
        mins = info.duration / 60.0
        max_mins = MAX_FILE_DURATION_S / 60.0
        return FileResult(
            input_path=input_path,
            output_path=None,
            status="error",
            channels=info.channels,
            is_mono=(info.channels == 1),
            message=(
                f"Duración excede el límite seguro ({mins:.1f} min > {max_mins:.0f} min). "
                "Divide el archivo antes de procesarlo."
            ),
        )

    skipped, skip_reason = is_already_processed(
        input_path,
        ffprobe_tags=info.tags,
        suffix=suffix,
    )
    if skipped:
        return FileResult(
            input_path=input_path,
            output_path=None,
            status="saltado",
            channels=info.channels,
            is_mono=(info.channels == 1),
            message=skip_reason,
        )

    output_path = build_output_path(
        input_path=input_path,
        input_root=input_root,
        output_root=output_root,
        output_format=output_format,
        add_suffix=add_suffix,
        suffix=suffix,
    )

    if output_path.resolve() == input_path.resolve():
        return FileResult(
            input_path=input_path,
            output_path=output_path,
            status="error",
            channels=info.channels,
            is_mono=(info.channels == 1),
            message="La ruta de salida coincide con el original; operación cancelada por seguridad.",
        )

    out_channels = 1 if info.channels == 1 else 2
    is_mono = info.channels == 1
    meta = extract_metadata(input_path, ffprobe_tags=info.tags)

    is_long_file = info.duration > _LONG_FILE_THRESHOLD_S
    dsp_guard = _LONG_FILE_DSP_LOCK if is_long_file else contextlib.nullcontext()

    with dsp_guard:
        # Etapa 1: Decodificar a PCM float32, 48 kHz (manteniendo mono o estéreo)
        _report(20, "Decodificando a 48 kHz")
        raw_audio, sr = decode_to_float32(
            input_path,
            binaries.ffmpeg,
            channels=info.channels,
            sample_rate=TARGET_SAMPLE_RATE,
        )
        before = measure_array(raw_audio, sample_rate=sr)
        if not math.isfinite(before.integrated_lufs):
            del raw_audio
            return FileResult(
                input_path=input_path,
                output_path=None,
                status="error",
                channels=info.channels,
                is_mono=is_mono,
                lufs_before=before.integrated_lufs,
                true_peak_before_dbtp=before.true_peak_dbtp,
                message="El archivo es silencio puro y no se puede normalizar.",
            )

        ext = output_path.suffix.lower()
        # Margen de seguridad contra sobrepicos introducidos por códecs con pérdida (MP3/AAC/OGG)
        codec_headroom_db = 0.35 if ext in _LOSSY_EXTENSIONS else 0.05

        # Etapas 2 a 8: Cadena DSP completa en NumPy/SciPy
        _report(45, "Procesando DSP")
        processed_f32, _diag = process_audio_chain(
            raw_audio,
            preset=preset,
            sample_rate=sr,
            codec_headroom_db=codec_headroom_db,
        )
        # Liberar el buffer original antes de exportar y verificar para reducir el pico de RAM
        del raw_audio
        if is_long_file:
            gc.collect()

        with tempfile.TemporaryDirectory(prefix="radio_proc_dsp_") as tmp_dir:
            _report(75, "Codificando")
            master_wav = Path(tmp_dir) / "processed_f32.wav"
            _write_temp_float_wav(master_wav, processed_f32, sr)
            _encode_from_wav(
                wav_path=master_wav,
                output_path=output_path,
                channels=out_channels,
                meta=meta,
                preset_name=preset.name,
                binaries=binaries,
            )

            # Verificación sobre el archivo final exportado (pasada de corrección si hace falta)
            _report(90, "Verificando LUFS")
            after = measure_file(output_path, binaries)
            work: np.ndarray | None = None
            extra_margin = codec_headroom_db

            for _attempt in range(3):
                lufs_error = preset.target_lufs - after.integrated_lufs
                tp_exceeded = after.true_peak_dbtp > preset.true_peak_dbtp
                if abs(lufs_error) <= LOUDNESS_TOLERANCE_LU and not tp_exceeded:
                    break

                if work is None:
                    work = processed_f32.astype(np.float64)

                if abs(lufs_error) > LOUDNESS_TOLERANCE_LU:
                    work = work * math.pow(10.0, lufs_error / 20.0)

                if tp_exceeded:
                    extra_margin += (after.true_peak_dbtp - preset.true_peak_dbtp) + 0.20

                target_ceiling = preset.true_peak_dbtp - extra_margin
                work, _ = apply_true_peak_limiter(
                    work,
                    ceiling_dbtp=target_ceiling,
                    config=preset.limiter,
                    sample_rate=sr,
                )

                _write_temp_float_wav(master_wav, work.astype(np.float32), sr)
                _encode_from_wav(
                    wav_path=master_wav,
                    output_path=output_path,
                    channels=out_channels,
                    meta=meta,
                    preset_name=preset.name,
                    binaries=binaries,
                )
                after = measure_file(output_path, binaries)

        del processed_f32
        if work is not None:
            del work
        gc.collect()

    # Conservar metadatos, portada y marca de procesado
    _report(96, "Copiando metadatos")
    write_metadata(output_path, meta, preset_name=preset.name)
    _report(100, "Listo")

    notes: list[str] = []
    if is_mono:
        notes.append("Archivo mono: se conservó en mono.")
    if abs(after.integrated_lufs - preset.target_lufs) > LOUDNESS_TOLERANCE_LU:
        notes.append(
            f"Aviso: sonoridad final ({after.integrated_lufs:.2f} LUFS) fuera de ±0.5 LU del objetivo."
        )
    if after.true_peak_dbtp > preset.true_peak_dbtp:
        notes.append(
            f"Aviso: pico verdadero ({after.true_peak_dbtp:.2f} dBTP) supera techo ({preset.true_peak_dbtp:.1f} dBTP)."
        )

    gain_applied = after.integrated_lufs - before.integrated_lufs
    return FileResult(
        input_path=input_path,
        output_path=output_path,
        status="listo",
        channels=out_channels,
        is_mono=is_mono,
        lufs_before=before.integrated_lufs,
        lufs_after=after.integrated_lufs,
        true_peak_before_dbtp=before.true_peak_dbtp,
        true_peak_after_dbtp=after.true_peak_dbtp,
        gain_applied_db=gain_applied,
        message=" ".join(notes),
    )
