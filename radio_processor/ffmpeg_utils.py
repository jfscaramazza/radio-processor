"""Detección segura de FFmpeg/FFprobe y utilidades de inspección y decodificación."""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import TARGET_SAMPLE_RATE


@dataclass(frozen=True)
class FFmpegBinaries:
    ffmpeg: Path
    ffprobe: Path


@dataclass(frozen=True)
class AudioInfo:
    channels: int
    sample_rate: int
    duration: float
    codec_name: str
    format_name: str
    has_cover_art: bool
    tags: dict[str, str]


def _ffmpeg_supports_loudnorm(ffmpeg_bin: Path) -> bool:
    """Verifica que el binario de FFmpeg tenga el filtro loudnorm (FFmpeg >= 3.1 moderno)."""
    try:
        proc = subprocess.run(
            [str(ffmpeg_bin), "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and "loudnorm" in proc.stdout


def _sibling_ffprobe(ffmpeg_bin: Path) -> Path | None:
    name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    candidate = ffmpeg_bin.parent / name
    if candidate.is_file():
        return candidate
    found = shutil.which(name)
    return Path(found) if found else None


def _candidate_ffmpeg_paths(explicit_path: str | None = None) -> list[Path]:
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates: list[Path] = []

    if explicit_path:
        candidates.append(Path(explicit_path))

    env_path = os.environ.get("RADIO_PROCESSOR_FFMPEG")
    if env_path:
        candidates.append(Path(env_path))

    # Binario empaquetado con PyInstaller (Fase 4)
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "bin" / exe)
        candidates.append(Path(sys._MEIPASS) / exe)

    # Carpeta local bin/ del proyecto (útil antes de empaquetar)
    project_root = Path(__file__).resolve().parent.parent
    candidates.append(project_root / "bin" / exe)

    # PATH del sistema
    in_path = shutil.which(exe)
    if in_path:
        candidates.append(Path(in_path))

    # Rutas estándar de Homebrew en macOS (Apple Silicon e Intel)
    if sys.platform == "darwin":
        candidates.extend(
            [
                Path("/opt/homebrew/bin/ffmpeg"),
                Path("/opt/homebrew/opt/ffmpeg/bin/ffmpeg"),
                Path("/usr/local/opt/ffmpeg/bin/ffmpeg"),
                Path("/usr/local/bin/ffmpeg"),
            ]
        )

    # Eliminar duplicados preservando el orden
    unique: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        key = str(p)
        if key not in seen and p.is_file():
            seen.add(key)
            unique.append(p)
    return unique


@functools.lru_cache(maxsize=8)
def find_ffmpeg_binaries(explicit_ffmpeg: str | None = None) -> FFmpegBinaries:
    """Encuentra un binario de FFmpeg moderno (con filtro loudnorm) y su ffprobe."""
    candidates = _candidate_ffmpeg_paths(explicit_ffmpeg)
    if not candidates:
        raise FileNotFoundError(
            "No se encontró FFmpeg en el sistema. Instala FFmpeg o indica su ruta con --ffmpeg."
        )

    for ffmpeg_bin in candidates:
        if _ffmpeg_supports_loudnorm(ffmpeg_bin):
            ffprobe_bin = _sibling_ffprobe(ffmpeg_bin)
            if ffprobe_bin is None:
                raise FileNotFoundError(
                    f"Se encontró FFmpeg en {ffmpeg_bin}, pero falta ffprobe junto a él."
                )
            return FFmpegBinaries(ffmpeg=ffmpeg_bin, ffprobe=ffprobe_bin)

    found_list = ", ".join(str(p) for p in candidates)
    raise RuntimeError(
        "Se encontró FFmpeg, pero ninguna versión instalada incluye el filtro 'loudnorm'. "
        f"Binarios revisados: {found_list}. Actualiza FFmpeg (ej. brew install ffmpeg)."
    )


def probe_audio(path: Path, ffprobe_bin: Path) -> AudioInfo:
    """Inspecciona canales, frecuencia, duración, portada y etiquetas con ffprobe."""
    cmd = [
        str(ffprobe_bin),
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe falló al leer {path.name}: {proc.stderr.strip()}")

    data: dict[str, Any] = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio_stream is None:
        raise ValueError(f"El archivo {path.name} no contiene ninguna pista de audio.")

    has_cover = any(
        s.get("codec_type") == "video"
        and (
            s.get("disposition", {}).get("attached_pic") == 1
            or s.get("codec_name") in {"mjpeg", "png", "bmp", "webp"}
        )
        for s in streams
    )

    merged_tags: dict[str, str] = {}
    for source in (fmt.get("tags"), audio_stream.get("tags")):
        if isinstance(source, dict):
            for k, v in source.items():
                if v is not None:
                    merged_tags[str(k).lower()] = str(v)

    channels = int(audio_stream.get("channels", 2))
    sample_rate = int(audio_stream.get("sample_rate", TARGET_SAMPLE_RATE))
    duration_raw = fmt.get("duration") or audio_stream.get("duration") or 0.0
    duration = float(duration_raw)

    return AudioInfo(
        channels=channels,
        sample_rate=sample_rate,
        duration=duration,
        codec_name=str(audio_stream.get("codec_name", "")),
        format_name=str(fmt.get("format_name", "")),
        has_cover_art=has_cover,
        tags=merged_tags,
    )


def decode_to_float32(
    path: Path,
    ffmpeg_bin: Path,
    channels: int,
    sample_rate: int = TARGET_SAMPLE_RATE,
    start_s: float | None = None,
    duration_s: float | None = None,
) -> tuple[np.ndarray, int]:
    """Decodifica un archivo (o un fragmento) a PCM float32 a 48 kHz (mono o estéreo)."""
    out_channels = 1 if channels == 1 else 2
    cmd = [str(ffmpeg_bin), "-v", "error"]
    if start_s is not None and start_s > 0.0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    if duration_s is not None and duration_s > 0.0:
        cmd.extend(["-t", f"{duration_s:.3f}"])
    cmd.extend(
        [
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            str(out_channels),
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg no pudo decodificar {path.name}: {err}")

    raw = np.frombuffer(proc.stdout, dtype="<f4")
    if raw.size == 0:
        raise ValueError(f"El archivo decodificado está vacío: {path.name}")

    usable = (raw.size // out_channels) * out_channels
    audio = raw[:usable].reshape(-1, out_channels).copy()
    return audio, sample_rate
