"""Cadena DSP Fase 1 basada en FFmpeg (highpass, EQ, acompressor, loudnorm en 2 pasadas)."""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import LOUDNESS_TOLERANCE_LU, TARGET_SAMPLE_RATE
from .config import FileResult, Preset
from .ffmpeg_utils import FFmpegBinaries, probe_audio
from .metadata import (
    TrackMetadata,
    build_processed_comment,
    extract_metadata,
    is_already_processed,
    write_metadata,
)
from .metering import measure_file

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)
_LOSSY_EXTENSIONS = frozenset({".mp3", ".m4a", ".aac", ".ogg"})


def _db_to_linear(db_value: float) -> float:
    return math.pow(10.0, db_value / 20.0)


def build_pre_loudnorm_filters(preset: Preset) -> str:
    """Construye la cadena FFmpeg previa a loudnorm en el orden exacto de la especificación."""
    filters: list[str] = [
        # 1. Pasa-altos Butterworth 12 dB/oct (2.º orden) a 30 Hz
        f"highpass=f={preset.highpass_hz:g}:poles=2",
        # 2. Ecualización estándar (biquads)
        (
            f"bass=g={preset.eq.low_shelf.gain_db:g}:"
            f"f={preset.eq.low_shelf.freq:g}:t=q:w={preset.eq.low_shelf.q:g}"
        ),
    ]

    for band in preset.eq.peaking:
        filters.append(f"equalizer=f={band.freq:g}:t=q:w={band.q:g}:g={band.gain_db:g}")

    filters.append(
        f"treble=g={preset.eq.high_shelf.gain_db:g}:"
        f"f={preset.eq.high_shelf.freq:g}:t=q:w={preset.eq.high_shelf.q:g}"
    )

    if preset.lowpass_hz is not None:
        filters.append(f"lowpass=f={preset.lowpass_hz:g}:poles=2")

    # 3. Compresor de Fase 1 (acompressor con rodilla suave y enlace estéreo RMS)
    comp = preset.phase1_compressor
    threshold_lin = min(1.0, max(0.001, _db_to_linear(comp.threshold_db)))
    knee_lin = min(8.0, max(1.0, _db_to_linear(comp.knee_db)))
    makeup_lin = min(64.0, max(1.0, _db_to_linear(comp.makeup_db)))
    filters.append(
        "acompressor="
        f"threshold={threshold_lin:.6f}:"
        f"ratio={comp.ratio:g}:"
        f"attack={comp.attack_ms:g}:"
        f"release={comp.release_ms:g}:"
        f"knee={knee_lin:.6f}:"
        f"makeup={makeup_lin:.6f}:"
        "link=average:detection=rms"
    )

    return ",".join(filters)


def resolve_output_extension(input_path: Path, output_format: str) -> str:
    """Determina la extensión final del archivo exportado."""
    if output_format == "wav":
        return ".wav"
    if output_format == "flac":
        return ".flac"
    if output_format == "mp3":
        return ".mp3"
    # "same": conservar el formato original (raw .aac se envuelve en .m4a para conservar metadatos)
    ext = input_path.suffix.lower()
    if ext == ".aac":
        return ".m4a"
    return ext


def build_output_path(
    input_path: Path,
    input_root: Path,
    output_root: Path,
    output_format: str,
    add_suffix: bool,
    suffix: str,
) -> Path:
    """Calcula la ruta de salida conservando subcarpetas relativas (o en raíz si viene de otra ruta)."""
    try:
        rel_parent = input_path.parent.relative_to(input_root)
    except ValueError:
        rel_parent = Path(".")
    ext = resolve_output_extension(input_path, output_format)
    stem = f"{input_path.stem}{suffix}" if add_suffix else input_path.stem
    return output_root / rel_parent / f"{stem}{ext}"


def _codec_args_for_extension(ext: str) -> list[str]:
    """Argumentos de codificación de FFmpeg según el formato de salida."""
    if ext == ".wav":
        return ["-c:a", "pcm_s24le", "-ar", str(TARGET_SAMPLE_RATE)]
    if ext == ".flac":
        return [
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            "-bits_per_raw_sample",
            "24",
            "-ar",
            str(TARGET_SAMPLE_RATE),
        ]
    if ext == ".mp3":
        return ["-c:a", "libmp3lame", "-b:a", "320k", "-ar", str(TARGET_SAMPLE_RATE), "-id3v2_version", "3"]
    if ext == ".m4a":
        return ["-c:a", "aac", "-b:a", "256k", "-ar", str(TARGET_SAMPLE_RATE)]
    if ext == ".ogg":
        return ["-c:a", "libvorbis", "-q:a", "8", "-ar", str(TARGET_SAMPLE_RATE)]
    raise ValueError(f"Extensión de salida no soportada: {ext}")


def _metadata_cli_args(meta: TrackMetadata, preset_name: str) -> list[str]:
    """Etiquetas básicas por CLI de FFmpeg (especialmente útil para RIFF INFO en WAV)."""
    args: list[str] = []
    if meta.title:
        args.extend(["-metadata", f"title={meta.title}"])
    if meta.artist:
        args.extend(["-metadata", f"artist={meta.artist}"])
    if meta.album:
        args.extend(["-metadata", f"album={meta.album}"])
    if meta.genre:
        args.extend(["-metadata", f"genre={meta.genre}"])
    if meta.date:
        args.extend(["-metadata", f"date={meta.date}"])
    comment = build_processed_comment(meta.comment, preset_name)
    args.extend(["-metadata", f"comment={comment}"])
    return args


def _run_ffmpeg(cmd: list[str], context: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"FFmpeg falló durante {context}:\n{tail}")
    return proc


def _parse_loudnorm_json(stderr_text: str) -> dict[str, Any]:
    matches = _LOUDNORM_JSON_RE.findall(stderr_text)
    if not matches:
        raise RuntimeError("No se pudo leer la medición JSON del filtro loudnorm de FFmpeg.")
    return json.loads(matches[-1])


def _is_finite_loudnorm(stats: dict[str, Any]) -> bool:
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        try:
            val = float(stats[key])
        except (KeyError, ValueError, TypeError):
            return False
        if not math.isfinite(val):
            return False
    return True


def _encode_from_wav(
    wav_path: Path,
    output_path: Path,
    channels: int,
    meta: TrackMetadata,
    preset_name: str,
    binaries: FFmpegBinaries,
    extra_filter: str | None = None,
) -> None:
    ext = output_path.suffix.lower()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binaries.ffmpeg),
        "-y",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        str(wav_path),
        "-map",
        "0:a:0",
        "-ac",
        str(channels),
    ]
    if extra_filter:
        cmd.extend(["-af", extra_filter])
    cmd.extend(_codec_args_for_extension(ext))
    cmd.extend(_metadata_cli_args(meta, preset_name))
    cmd.append(str(output_path))
    _run_ffmpeg(cmd, f"codificación a {output_path.name}")


def process_file_phase1(
    input_path: Path,
    input_root: Path,
    output_root: Path,
    preset: Preset,
    output_format: str,
    add_suffix: bool,
    suffix: str,
    binaries: FFmpegBinaries,
) -> FileResult:
    """Procesa un solo archivo con la cadena FFmpeg de Fase 1 + verificación ITU-R BS.1770-4."""
    try:
        info = probe_audio(input_path, binaries.ffprobe)
    except Exception as exc:
        return FileResult(
            input_path=input_path,
            output_path=None,
            status="error",
            message=f"No se pudo inspeccionar el archivo: {exc}",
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

    # Medición inicial con pyloudnorm + pico verdadero x4
    before = measure_file(input_path, binaries)
    if not math.isfinite(before.integrated_lufs):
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
    # Pequeño margen de seguridad para evitar que el códec con pérdida supere el techo dBTP
    codec_margin_db = 0.35 if ext in _LOSSY_EXTENSIONS else 0.08
    effective_tp_db = preset.true_peak_dbtp - codec_margin_db

    pre_chain = build_pre_loudnorm_filters(preset)
    pass1_filter = (
        f"{pre_chain},"
        f"loudnorm=I={preset.target_lufs:g}:TP={effective_tp_db:g}:"
        f"LRA={preset.lra_target:g}:print_format=json"
    )

    # Pasada 1: análisis de loudnorm después de HPF + EQ + acompressor
    pass1_cmd = [
        str(binaries.ffmpeg),
        "-hide_banner",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-ac",
        str(out_channels),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-af",
        pass1_filter,
        "-f",
        "null",
        "-",
    ]
    pass1_proc = _run_ffmpeg(pass1_cmd, f"análisis loudnorm (pasada 1) de {input_path.name}")
    stats = _parse_loudnorm_json(pass1_proc.stderr)

    # Pasada 2: aplicación lineal en float32 temporal
    if _is_finite_loudnorm(stats):
        pass2_filter = (
            f"{pre_chain},"
            f"loudnorm=I={preset.target_lufs:g}:TP={effective_tp_db:g}:"
            f"LRA={preset.lra_target:g}:"
            f"measured_I={stats['input_i']}:"
            f"measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:"
            f"measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}:"
            "linear=true:print_format=summary,"
            f"aresample={TARGET_SAMPLE_RATE}"
        )
    else:
        pass2_filter = (
            f"{pre_chain},"
            f"loudnorm=I={preset.target_lufs:g}:TP={effective_tp_db:g}:"
            f"LRA={preset.lra_target:g},"
            f"aresample={TARGET_SAMPLE_RATE}"
        )

    with tempfile.TemporaryDirectory(prefix="radio_proc_") as tmp_dir:
        master_wav = Path(tmp_dir) / "master_f32.wav"
        pass2_cmd = [
            str(binaries.ffmpeg),
            "-y",
            "-hide_banner",
            "-v",
            "error",
            "-i",
            str(input_path),
            "-map",
            "0:a:0",
            "-ac",
            str(out_channels),
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-af",
            pass2_filter,
            "-c:a",
            "pcm_f32le",
            str(master_wav),
        ]
        _run_ffmpeg(pass2_cmd, f"procesamiento (pasada 2) de {input_path.name}")

        # Codificar archivo final y verificar LUFS + True Peak con pyloudnorm
        _encode_from_wav(
            wav_path=master_wav,
            output_path=output_path,
            channels=out_channels,
            meta=meta,
            preset_name=preset.name,
            binaries=binaries,
        )
        after = measure_file(output_path, binaries)

        # Corrección automática si se desvía > 0.5 LU o supera el techo true-peak
        cumulative_trim_db = 0.0
        for attempt in range(3):
            lufs_error = preset.target_lufs - after.integrated_lufs
            tp_exceeded = after.true_peak_dbtp > preset.true_peak_dbtp
            if abs(lufs_error) <= LOUDNESS_TOLERANCE_LU and not tp_exceeded:
                break

            if abs(lufs_error) > LOUDNESS_TOLERANCE_LU:
                cumulative_trim_db += lufs_error

            # Si el pico verdadero se pasó, ajustamos el techo efectivo un poco más abajo
            tp_margin = codec_margin_db + (0.25 * (attempt + 1) if tp_exceeded else 0.0)
            limit_db = preset.true_peak_dbtp - tp_margin
            limit_lin = min(1.0, max(0.0625, _db_to_linear(limit_db)))

            # Sobremuestreo x4 (192 kHz) alrededor de alimiter para limitar picos verdaderos
            correction_filter = (
                f"volume={cumulative_trim_db:.4f}dB,"
                f"aresample={TARGET_SAMPLE_RATE * 4},"
                f"alimiter=limit={limit_lin:.6f}:attack=5:release=50:level=false:latency=true,"
                f"aresample={TARGET_SAMPLE_RATE}"
            )
            _encode_from_wav(
                wav_path=master_wav,
                output_path=output_path,
                channels=out_channels,
                meta=meta,
                preset_name=preset.name,
                binaries=binaries,
                extra_filter=correction_filter,
            )
            after = measure_file(output_path, binaries)

    # Escribir metadatos completos, portada y marca de procesado
    write_metadata(output_path, meta, preset_name=preset.name)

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
