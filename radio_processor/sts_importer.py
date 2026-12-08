"""Traductor e importador de presets de Stereo Tool (.sts) a presets.json."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import get_default_presets_path


@dataclass(frozen=True)
class STSImportResult:
    preset_name: str
    preset_dict: dict[str, Any]
    translated_items: tuple[str, ...]
    ignored_items: tuple[str, ...]
    saved_to: Path | None = None


def _parse_sts_lines(text: str) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Lee un archivo .sts (formato texto INI) devolviendo secciones y mapa plano."""
    sections: dict[str, dict[str, str]] = {}
    flat: dict[str, str] = {}
    current_section = "root"
    sections[current_section] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line[1:-1].strip().lower()
            sections.setdefault(current_section, {})
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            k = key.strip().lower()
            v = value.strip()
            sections.setdefault(current_section, {})[k] = v
            flat[k] = v
            flat[f"{current_section}.{k}"] = v

    return sections, flat


def _find_float(flat: dict[str, str], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in flat:
            try:
                return float(flat[key].replace(",", "."))
            except ValueError:
                continue
    return None


def _find_bool(flat: dict[str, str], keys: tuple[str, ...]) -> bool | None:
    for key in keys:
        if key in flat:
            val = flat[key].strip().lower()
            if val in {"1", "true", "yes", "on", "si", "sí"}:
                return True
            if val in {"0", "false", "no", "off"}:
                return False
    return None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def translate_sts_text(
    sts_text: str,
    preset_name: str,
    base_presets_path: Path | None = None,
) -> STSImportResult:
    """Traduce el contenido de un .sts de Stereo Tool a un preset compatible."""
    base_path = base_presets_path or get_default_presets_path()
    with base_path.open("r", encoding="utf-8") as fh:
        base_payload = json.load(fh)

    base_template = copy.deepcopy(base_payload["presets"]["Radio Streaming"])
    sections, flat = _parse_sts_lines(sts_text)
    if not flat:
        raise ValueError("El archivo .sts no contiene parámetros legibles.")

    translated: list[str] = []
    ignored: list[str] = []

    # 1. Sonoridad objetivo / Pre-énfasis / Techo
    lufs = _find_float(flat, ("loudness.target", "target_lufs", "bs1770.target", "output.lufs"))
    if lufs is not None:
        base_template["target_lufs"] = round(_clamp(lufs, -18.0, -9.0), 2)
        translated.append(f"Objetivo LUFS ({base_template['target_lufs']} LUFS)")

    # 2. Declipper
    declip_on = _find_bool(flat, ("declipper.enabled", "declipper.enable", "declipper"))
    if declip_on is not None:
        base_template["declipper"]["enabled"] = declip_on
        translated.append(f"Declipper ({'activo' if declip_on else 'apagado'})")

    # 3. AGC
    agc_gain = _find_float(
        flat,
        ("agc.max_gain", "agc.maxgain", "agc.range", "agc.drive", "wideband_agc.max_gain"),
    )
    if agc_gain is not None:
        # Si viene en dB (ej. 6..12) o porcentaje/drive
        max_g = _clamp(abs(agc_gain), 3.0, 12.0) if abs(agc_gain) <= 15.0 else _clamp(agc_gain / 10.0, 3.0, 12.0)
        base_template["agc"]["max_gain_db"] = round(max_g, 2)
        base_template["agc"]["min_gain_db"] = round(-max_g, 2)
        translated.append(f"AGC (±{max_g:.1f} dB)")

    # 4. Ecualizador
    eq_low = _find_float(flat, ("eq.low", "equalizer.low", "eq.bass", "equalizer.band1"))
    eq_mid = _find_float(flat, ("eq.mid", "equalizer.mid", "equalizer.band3"))
    eq_high = _find_float(flat, ("eq.high", "equalizer.high", "eq.treble", "equalizer.band6"))
    if eq_low is not None:
        base_template["eq"]["low_shelf"]["gain_db"] = round(_clamp(eq_low, -6.0, 6.0), 2)
        translated.append("EQ graves")
    if eq_mid is not None:
        base_template["eq"]["peaking"][1]["gain_db"] = round(_clamp(eq_mid, -6.0, 6.0), 2)
        translated.append("EQ medios")
    if eq_high is not None:
        base_template["eq"]["high_shelf"]["gain_db"] = round(_clamp(eq_high, -6.0, 6.0), 2)
        translated.append("EQ agudos")

    # 5. Compresor multibanda (mapear drive/ratio general o por bandas)
    mb_drive = _find_float(flat, ("multiband.drive", "mb.drive", "compressor.drive"))
    mb_ratio = _find_float(flat, ("multiband.ratio", "mb.ratio", "compressor.ratio"))
    if mb_drive is not None or mb_ratio is not None:
        for band in base_template["multiband"]["bands"]:
            if mb_ratio is not None:
                band["ratio"] = round(_clamp(mb_ratio, 1.2, 6.0), 2)
            if mb_drive is not None:
                delta = _clamp(mb_drive / 2.0, -1.5, 3.0)
                band["max_reduction_db"] = round(_clamp(band["max_reduction_db"] + delta, 1.0, 7.0), 2)
        translated.append("Multibanda 5 bandas")

    # 6. Expansor estéreo
    stereo_on = _find_bool(flat, ("stereo.enabled", "stereo_widener.enabled", "widener.enabled", "stereo.enable"))
    stereo_width = _find_float(flat, ("stereo.width", "stereo_widener.width", "widener.amount", "stereo.amount"))
    if stereo_on is not None:
        base_template["stereo_widener"]["enabled"] = stereo_on
        translated.append(f"Expansor estéreo ({'activo' if stereo_on else 'apagado'})")
    if stereo_width is not None:
        width = stereo_width if stereo_width <= 2.0 else 1.0 + (stereo_width - 100.0) / 200.0
        base_template["stereo_widener"]["width"] = round(_clamp(width, 0.8, 1.35), 2)
        if "Expansor estéreo" not in " ".join(translated):
            translated.append(f"Expansor estéreo (x{base_template['stereo_widener']['width']})")

    # 7. Soft Clipper
    clip_on = _find_bool(flat, ("clipper.enabled", "final_clipper.enabled", "clipper.enable"))
    clip_drive = _find_float(flat, ("clipper.drive", "final_clipper.drive", "clipper.amount"))
    if clip_on is not None:
        base_template["soft_clipper"]["enabled"] = clip_on
        translated.append(f"Soft Clipper ({'activo' if clip_on else 'apagado'})")
    if clip_drive is not None:
        base_template["soft_clipper"]["drive_db"] = round(_clamp(clip_drive, 0.0, 3.5), 2)
        if "Soft Clipper" not in " ".join(translated):
            translated.append(f"Soft Clipper (+{base_template['soft_clipper']['drive_db']} dB)")

    # 8. Detectar secciones exclusivas de Stereo Tool que se ignoran con aviso
    ignored_map = {
        "fm": "Codificador FM / Pre-énfasis FM",
        "mpx": "Generador MPX",
        "rds": "Codificador RDS",
        "delossifier": "Delossifier",
        "azimuth": "Corrección de azimut de cinta",
    }
    for sec_key, label in ignored_map.items():
        if any(sec_key in s for s in sections) or any(k.startswith(f"{sec_key}.") for k in flat):
            ignored.append(label)

    base_template["description"] = (
        f"Importado desde Stereo Tool (.sts) — traducido a nuestra cadena de streaming."
    )

    return STSImportResult(
        preset_name=preset_name,
        preset_dict=base_template,
        translated_items=tuple(translated) or ("Plantilla base Radio Streaming",),
        ignored_items=tuple(ignored),
    )


def import_sts_file(
    sts_path: Path,
    preset_name: str | None = None,
    presets_path: Path | None = None,
) -> STSImportResult:
    """Lee un archivo .sts, lo traduce y lo guarda dentro de presets.json."""
    if not sts_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo: {sts_path}")

    text = sts_path.read_text(encoding="utf-8", errors="replace")
    target_name = (preset_name or sts_path.stem).strip() or "StereoTool Importado"
    result = translate_sts_text(text, preset_name=target_name, base_presets_path=presets_path)

    dest_path = presets_path or get_default_presets_path()
    with dest_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    payload.setdefault("presets", {})[target_name] = result.preset_dict
    with dest_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    return STSImportResult(
        preset_name=result.preset_name,
        preset_dict=result.preset_dict,
        translated_items=result.translated_items,
        ignored_items=result.ignored_items,
        saved_to=dest_path,
    )
