"""Carga de presets editables (JSON) y estructuras de configuración."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import DEFAULT_SUFFIX, SUPPORTED_OUTPUT_FORMATS

SUPPORTED_ENGINES = ("dsp", "ffmpeg")


@dataclass(frozen=True)
class EQBand:
    freq: float
    gain_db: float
    q: float = 1.0


@dataclass(frozen=True)
class EQConfig:
    low_shelf: EQBand
    peaking: tuple[EQBand, ...]
    high_shelf: EQBand


@dataclass(frozen=True)
class Phase1CompressorConfig:
    threshold_db: float
    ratio: float
    attack_ms: float
    release_ms: float
    knee_db: float
    makeup_db: float


@dataclass(frozen=True)
class AGCConfig:
    target_lufs: float = -18.0
    max_gain_db: float = 6.0
    min_gain_db: float = -6.0
    attack_s: float = 1.5
    release_s: float = 4.0
    gate_lufs: float = -50.0


@dataclass(frozen=True)
class MultibandBandConfig:
    name: str
    ratio: float
    attack_ms: float
    release_ms: float
    max_reduction_db: float
    threshold_offset_db: float = -9.0


@dataclass(frozen=True)
class MultibandConfig:
    crossovers_hz: tuple[float, ...]
    knee_db: float
    bands: tuple[MultibandBandConfig, ...]


@dataclass(frozen=True)
class DeEsserConfig:
    low_hz: float = 5000.0
    high_hz: float = 8000.0
    max_reduction_db: float = 3.0


@dataclass(frozen=True)
class LimiterConfig:
    lookahead_ms: float = 5.0
    oversample: int = 4
    release_ms: float = 50.0


@dataclass(frozen=True)
class DeclipperConfig:
    enabled: bool = True
    threshold: float = 0.98


@dataclass(frozen=True)
class StereoWidenerConfig:
    enabled: bool = True
    width: float = 1.12
    bass_mono_hz: float = 120.0


@dataclass(frozen=True)
class SoftClipperConfig:
    enabled: bool = True
    drive_db: float = 1.0
    ceiling_db: float = -1.6


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    target_lufs: float
    true_peak_dbtp: float
    lra_target: float
    highpass_hz: float
    lowpass_hz: float | None
    eq: EQConfig
    phase1_compressor: Phase1CompressorConfig
    agc: AGCConfig
    multiband: MultibandConfig
    deesser: DeEsserConfig
    limiter: LimiterConfig = field(default_factory=LimiterConfig)
    declipper: DeclipperConfig = field(default_factory=DeclipperConfig)
    stereo_widener: StereoWidenerConfig = field(default_factory=StereoWidenerConfig)
    soft_clipper: SoftClipperConfig = field(default_factory=SoftClipperConfig)
    raw_data: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class ProcessingOptions:
    input_dir: Path
    output_dir: Path
    preset: Preset
    output_format: str = "same"
    add_suffix: bool = False
    suffix: str = DEFAULT_SUFFIX
    recursive: bool = False
    workers: int = 2
    ffmpeg_path: str | None = None
    engine: str = "dsp"

    def __post_init__(self) -> None:
        if self.output_format not in SUPPORTED_OUTPUT_FORMATS:
            raise ValueError(
                f"Formato de salida no soportado: {self.output_format}. "
                f"Usa uno de: {', '.join(SUPPORTED_OUTPUT_FORMATS)}"
            )
        if self.engine not in SUPPORTED_ENGINES:
            raise ValueError(
                f"Motor DSP no soportado: {self.engine}. "
                f"Usa uno de: {', '.join(SUPPORTED_ENGINES)}"
            )


@dataclass
class FileResult:
    input_path: Path
    output_path: Path | None
    status: str  # "listo", "saltado", "error"
    channels: int = 0
    is_mono: bool = False
    lufs_before: float | None = None
    lufs_after: float | None = None
    true_peak_before_dbtp: float | None = None
    true_peak_after_dbtp: float | None = None
    gain_applied_db: float | None = None
    message: str = ""


def get_assets_dir() -> Path:
    """Devuelve la carpeta assets/ (funciona en desarrollo y en PyInstaller)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(sys._MEIPASS) / "assets"
        if bundled.is_dir():
            return bundled
    return Path(__file__).resolve().parent.parent / "assets"


def get_default_presets_path() -> Path:
    """Devuelve la ruta de presets.json (funciona en desarrollo y en PyInstaller)."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        # Permitir que el usuario coloque un presets.json editable junto al ejecutable o .app
        candidates = [exe_dir / "presets.json"]
        if sys.platform == "darwin" and len(exe_dir.parents) >= 3:
            candidates.append(exe_dir.parents[2].parent / "presets.json")
        if hasattr(sys, "_MEIPASS"):
            candidates.append(Path(sys._MEIPASS) / "presets.json")
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    return Path(__file__).resolve().parent.parent / "presets.json"


def _parse_band(data: dict[str, Any]) -> EQBand:
    return EQBand(
        freq=float(data["freq"]),
        gain_db=float(data["gain_db"]),
        q=float(data.get("q", 1.0)),
    )


def load_presets(presets_path: Path | None = None) -> tuple[str, dict[str, Preset]]:
    """Carga todos los presets desde presets.json."""
    path = presets_path or get_default_presets_path()
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de presets: {path}")

    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    raw_presets = payload.get("presets", {})
    if not raw_presets:
        raise ValueError(f"El archivo de presets no contiene presets válidos: {path}")

    presets: dict[str, Preset] = {}
    for name, cfg in raw_presets.items():
        eq_raw = cfg["eq"]
        comp_raw = cfg["phase1_compressor"]
        agc_raw = cfg.get("agc", {})
        mb_raw = cfg["multiband"]
        ds_raw = cfg.get("deesser", {})
        lim_raw = cfg.get("limiter", {})
        dec_raw = cfg.get("declipper", {})
        wid_raw = cfg.get("stereo_widener", {})
        clip_raw = cfg.get("soft_clipper", {})

        presets[name] = Preset(
            name=name,
            description=str(cfg.get("description", "")),
            target_lufs=float(cfg["target_lufs"]),
            true_peak_dbtp=float(cfg["true_peak_dbtp"]),
            lra_target=float(cfg.get("lra_target", 11.0)),
            highpass_hz=float(cfg.get("highpass_hz", 30.0)),
            lowpass_hz=float(cfg["lowpass_hz"]) if cfg.get("lowpass_hz") is not None else None,
            eq=EQConfig(
                low_shelf=_parse_band(eq_raw["low_shelf"]),
                peaking=tuple(_parse_band(b) for b in eq_raw.get("peaking", [])),
                high_shelf=_parse_band(eq_raw["high_shelf"]),
            ),
            phase1_compressor=Phase1CompressorConfig(
                threshold_db=float(comp_raw["threshold_db"]),
                ratio=float(comp_raw["ratio"]),
                attack_ms=float(comp_raw["attack_ms"]),
                release_ms=float(comp_raw["release_ms"]),
                knee_db=float(comp_raw["knee_db"]),
                makeup_db=float(comp_raw["makeup_db"]),
            ),
            agc=AGCConfig(
                target_lufs=float(agc_raw.get("target_lufs", -18.0)),
                max_gain_db=float(agc_raw.get("max_gain_db", 6.0)),
                min_gain_db=float(agc_raw.get("min_gain_db", -6.0)),
                attack_s=float(agc_raw.get("attack_s", 1.5)),
                release_s=float(agc_raw.get("release_s", 4.0)),
                gate_lufs=float(agc_raw.get("gate_lufs", -50.0)),
            ),
            multiband=MultibandConfig(
                crossovers_hz=tuple(float(f) for f in mb_raw["crossovers_hz"]),
                knee_db=float(mb_raw.get("knee_db", 6.0)),
                bands=tuple(
                    MultibandBandConfig(
                        name=str(b["name"]),
                        ratio=float(b["ratio"]),
                        attack_ms=float(b["attack_ms"]),
                        release_ms=float(b["release_ms"]),
                        max_reduction_db=float(b["max_reduction_db"]),
                        threshold_offset_db=float(b.get("threshold_offset_db", -9.0)),
                    )
                    for b in mb_raw["bands"]
                ),
            ),
            deesser=DeEsserConfig(
                low_hz=float(ds_raw.get("low_hz", 5000.0)),
                high_hz=float(ds_raw.get("high_hz", 8000.0)),
                max_reduction_db=float(ds_raw.get("max_reduction_db", 3.0)),
            ),
            limiter=LimiterConfig(
                lookahead_ms=float(lim_raw.get("lookahead_ms", 5.0)),
                oversample=int(lim_raw.get("oversample", 4)),
                release_ms=float(lim_raw.get("release_ms", 50.0)),
            ),
            declipper=DeclipperConfig(
                enabled=bool(dec_raw.get("enabled", True)),
                threshold=float(dec_raw.get("threshold", 0.98)),
            ),
            stereo_widener=StereoWidenerConfig(
                enabled=bool(wid_raw.get("enabled", False)),
                width=float(wid_raw.get("width", 1.0)),
                bass_mono_hz=float(wid_raw.get("bass_mono_hz", 120.0)),
            ),
            soft_clipper=SoftClipperConfig(
                enabled=bool(clip_raw.get("enabled", False)),
                drive_db=float(clip_raw.get("drive_db", 0.0)),
                ceiling_db=float(clip_raw.get("ceiling_db", -1.6)),
            ),
            raw_data=cfg,
        )

    default_name = str(payload.get("default_preset", next(iter(presets))))
    if default_name not in presets:
        default_name = next(iter(presets))

    return default_name, presets


def get_preset(name: str | None = None, presets_path: Path | None = None) -> Preset:
    """Obtiene un preset por nombre (insensible a mayúsculas) o el preset por defecto."""
    default_name, presets = load_presets(presets_path)
    if not name:
        return presets[default_name]

    if name in presets:
        return presets[name]

    lower_map = {k.lower(): v for k, v in presets.items()}
    if name.lower() in lower_map:
        return lower_map[name.lower()]

    available = ", ".join(presets.keys())
    raise KeyError(f"Preset desconocido '{name}'. Presets disponibles: {available}")
