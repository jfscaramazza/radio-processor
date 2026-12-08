"""Procesador offline por lotes estilo Stereo Tool para radio por streaming."""

from __future__ import annotations

__version__ = "1.0.0"

PROCESSED_TAG_MARKER = "RADIO_PROCESSOR_PROCESSED"
DEFAULT_SUFFIX = "_RADIO"
TARGET_SAMPLE_RATE = 48000
LOUDNESS_TOLERANCE_LU = 0.5

SUPPORTED_INPUT_EXTENSIONS = frozenset({".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg"})
SUPPORTED_OUTPUT_FORMATS = ("same", "wav", "flac", "mp3")

# Límites de seguridad para evitar colapsos de memoria o CPU
MAX_PARALLEL_WORKERS = 4
MAX_BATCH_FILES = 2000
MAX_FILE_DURATION_S = 1800.0  # 30 minutos por archivo
MAX_FILE_SIZE_MB = 500.0
MAX_PREVIEW_CACHE = 8
