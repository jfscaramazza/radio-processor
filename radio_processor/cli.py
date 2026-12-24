"""Interfaz de línea de comandos (CLI) para Fase 1."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import DEFAULT_SUFFIX, SUPPORTED_OUTPUT_FORMATS, __version__
from .batch import process_folder, process_single_file
from .config import SUPPORTED_ENGINES, FileResult, ProcessingOptions, get_preset, load_presets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radio-processor",
        description=(
            "Procesa por lotes archivos de música para radio por streaming "
            "(cadena DSP completa estilo Stereo Tool: AGC, EQ, multibanda 5 bandas, "
            "de-esser y limitador de pico verdadero)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "-i",
        "--input",
        dest="input_dir",
        type=Path,
        help="Carpeta o archivo individual de música original.",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_dir",
        type=Path,
        help="Carpeta donde se guardarán los archivos procesados.",
    )
    parser.add_argument(
        "-p",
        "--preset",
        default=None,
        help='Nombre del preset a usar (ej. "Radio Streaming", "Suave", "Fuerte").',
    )
    parser.add_argument(
        "-f",
        "--format",
        dest="output_format",
        choices=SUPPORTED_OUTPUT_FORMATS,
        default="same",
        help="Formato de salida: same (mismo formato), wav (48k/24b), flac o mp3 (320k).",
    )
    parser.add_argument(
        "--suffix",
        action="store_true",
        help=f"Agrega el sufijo {DEFAULT_SUFFIX} al nombre de cada archivo exportado.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Busca archivos también dentro de subcarpetas.",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="Número de archivos a procesar en paralelo (por defecto: hasta 4).",
    )
    parser.add_argument(
        "--presets-file",
        type=Path,
        default=None,
        help="Ruta a un archivo presets.json personalizado.",
    )
    parser.add_argument(
        "--ffmpeg",
        dest="ffmpeg_path",
        default=None,
        help="Ruta manual al binario de FFmpeg (opcional).",
    )
    parser.add_argument(
        "--engine",
        choices=SUPPORTED_ENGINES,
        default="dsp",
        help="Motor de procesamiento: dsp (Fase 2 completo, por defecto) o ffmpeg (Fase 1).",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="Muestra los presets disponibles en presets.json y termina.",
    )
    return parser


def _print_progress(done: int, total: int, res: FileResult) -> None:
    name = res.input_path.name
    if res.status == "listo":
        extra = f" | {res.message}" if res.message else ""
        print(
            f"[{done}/{total}] LISTO    {name} | "
            f"{res.lufs_before:.1f} -> {res.lufs_after:.1f} LUFS | "
            f"TP {res.true_peak_after_dbtp:.2f} dBTP{extra}"
        )
    elif res.status == "saltado":
        print(f"[{done}/{total}] SALTADO  {name} | {res.message}")
    else:
        print(f"[{done}/{total}] ERROR    {name} | {res.message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        default_name, presets = load_presets(args.presets_file)
        print("Presets disponibles:")
        for name, preset in presets.items():
            mark = " (por defecto)" if name == default_name else ""
            print(
                f"  - {name}{mark}: {preset.target_lufs:.1f} LUFS, "
                f"techo {preset.true_peak_dbtp:.1f} dBTP — {preset.description}"
            )
        return 0

    if not args.input_dir or not args.output_dir:
        parser.error("Debes indicar --input y --output (o usar --list-presets).")

    try:
        preset = get_preset(args.preset, presets_path=args.presets_file)
        if args.input_dir.is_file():
            print(
                f"Procesando archivo '{args.input_dir.name}' -> '{args.output_dir}' | "
                f"Motor: {args.engine} | "
                f"Preset: {preset.name} ({preset.target_lufs:.1f} LUFS / {preset.true_peak_dbtp:.1f} dBTP) | "
                f"Formato: {args.output_format}"
            )
            res, report_path = process_single_file(
                input_file=args.input_dir,
                output_dir=args.output_dir,
                preset=preset,
                output_format=args.output_format,
                add_suffix=args.suffix,
                engine=args.engine,
                ffmpeg_path=args.ffmpeg_path,
            )
            _print_progress(1, 1, res)
            results = [res]
        else:
            options = ProcessingOptions(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                preset=preset,
                output_format=args.output_format,
                add_suffix=args.suffix,
                recursive=args.recursive,
                workers=args.workers,
                ffmpeg_path=args.ffmpeg_path,
                engine=args.engine,
            )
            print(
                f"Procesando '{options.input_dir}' -> '{options.output_dir}' | "
                f"Motor: {options.engine} | "
                f"Preset: {preset.name} ({preset.target_lufs:.1f} LUFS / {preset.true_peak_dbtp:.1f} dBTP) | "
                f"Formato: {options.output_format}"
            )
            results, report_path = process_folder(options, on_file_done=_print_progress)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    ok_count = sum(1 for r in results if r.status == "listo")
    skip_count = sum(1 for r in results if r.status == "saltado")
    err_count = sum(1 for r in results if r.status == "error")

    print(
        f"\nResumen: {ok_count} procesados, {skip_count} saltados, {err_count} con error."
    )
    print(f"Reporte CSV guardado en: {report_path}")
    return 0 if err_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
