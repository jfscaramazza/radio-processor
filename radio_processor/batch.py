"""Procesamiento por lotes de carpetas y generación de reporte CSV."""

from __future__ import annotations

import csv
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from . import MAX_BATCH_FILES, MAX_PARALLEL_WORKERS, SUPPORTED_INPUT_EXTENSIONS
from .config import FileResult, ProcessingOptions
from .ffmpeg_utils import FFmpegBinaries, find_ffmpeg_binaries
from .pipeline_dsp import process_file_phase2
from .pipeline_ffmpeg import process_file_phase1

ProgressCallback = Callable[[int, int, FileResult], None]
FileStartCallback = Callable[[int, Path], None]
FileStageCallback = Callable[[int, Path, int, str], None]


def discover_audio_files(input_dir: Path, recursive: bool = False) -> list[Path]:
    """Busca archivos de audio soportados dentro de la carpeta de entrada."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"La carpeta de entrada no existe: {input_dir}")

    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    files = [
        p
        for p in iterator
        if p.is_file()
        and not p.name.startswith("._")
        and p.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS
    ]
    return sorted(files)


def _format_num(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.2f}"


def write_csv_report(results: list[FileResult], output_dir: Path) -> Path:
    """Genera el reporte CSV con métricas antes/después y avisos en la carpeta de salida."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "reporte_radio.csv"

    fieldnames = [
        "archivo",
        "estado",
        "canales",
        "lufs_antes",
        "lufs_despues",
        "pico_verdadero_antes_dbtp",
        "pico_verdadero_despues_dbtp",
        "ganancia_aplicada_db",
        "aviso_o_error",
    ]

    with report_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            channel_label = "mono" if res.is_mono else ("estéreo" if res.channels >= 2 else "")
            writer.writerow(
                {
                    "archivo": res.input_path.name,
                    "estado": res.status,
                    "canales": channel_label,
                    "lufs_antes": _format_num(res.lufs_before),
                    "lufs_despues": _format_num(res.lufs_after),
                    "pico_verdadero_antes_dbtp": _format_num(res.true_peak_before_dbtp),
                    "pico_verdadero_despues_dbtp": _format_num(res.true_peak_after_dbtp),
                    "ganancia_aplicada_db": _format_num(res.gain_applied_db),
                    "aviso_o_error": res.message,
                }
            )

    return report_path


def process_folder(
    options: ProcessingOptions,
    on_file_done: ProgressCallback | None = None,
    binaries: FFmpegBinaries | None = None,
    on_file_start: FileStartCallback | None = None,
    on_file_stage: FileStageCallback | None = None,
    cancel_event: threading.Event | None = None,
    files_override: list[Path] | None = None,
) -> tuple[list[FileResult], Path]:
    """Procesa todos los archivos de audio de una carpeta sin modificar los originales."""
    input_dir = options.input_dir.resolve()
    output_dir = options.output_dir.resolve()

    if input_dir == output_dir:
        raise ValueError(
            "La carpeta de salida no puede ser igual a la carpeta de entrada "
            "(los originales nunca se modifican ni se sobrescriben)."
        )

    ffmpeg_bins = binaries or find_ffmpeg_binaries(options.ffmpeg_path)
    files = (
        list(files_override)
        if files_override is not None
        else discover_audio_files(input_dir, recursive=options.recursive)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(files)
    if total == 0:
        report_path = write_csv_report([], output_dir)
        return [], report_path

    if total > MAX_BATCH_FILES:
        raise ValueError(
            f"La carpeta tiene {total} archivos y el límite seguro por lote es {MAX_BATCH_FILES}. "
            "Divide el catálogo en subcarpetas para evitar saturar el sistema."
        )

    workers = max(1, min(options.workers, MAX_PARALLEL_WORKERS, total))
    results_by_index: dict[int, FileResult] = {}

    def _run_one(idx: int, audio_path: Path) -> tuple[int, FileResult]:
        if cancel_event is not None and cancel_event.is_set():
            return idx, FileResult(
                input_path=audio_path,
                output_path=None,
                status="saltado",
                message="Cancelado por el usuario.",
            )

        if on_file_start:
            on_file_start(idx, audio_path)

        stage_cb = (
            (lambda pct, stage: on_file_stage(idx, audio_path, pct, stage))
            if on_file_stage
            else None
        )

        try:
            if options.engine == "dsp":
                res = process_file_phase2(
                    input_path=audio_path,
                    input_root=input_dir,
                    output_root=output_dir,
                    preset=options.preset,
                    output_format=options.output_format,
                    add_suffix=options.add_suffix,
                    suffix=options.suffix,
                    binaries=ffmpeg_bins,
                    on_stage=stage_cb,
                )
            else:
                res = process_file_phase1(
                    input_path=audio_path,
                    input_root=input_dir,
                    output_root=output_dir,
                    preset=options.preset,
                    output_format=options.output_format,
                    add_suffix=options.add_suffix,
                    suffix=options.suffix,
                    binaries=ffmpeg_bins,
                )
        except Exception as exc:
            res = FileResult(
                input_path=audio_path,
                output_path=None,
                status="error",
                message=str(exc),
            )
        return idx, res

    completed = 0
    if workers == 1:
        for idx, audio_path in enumerate(files):
            _, res = _run_one(idx, audio_path)
            results_by_index[idx] = res
            completed += 1
            if on_file_done:
                on_file_done(completed, total, res)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_one, idx, p) for idx, p in enumerate(files)]
            for future in as_completed(futures):
                idx, res = future.result()
                results_by_index[idx] = res
                completed += 1
                if on_file_done:
                    on_file_done(completed, total, res)

    ordered_results = [results_by_index[i] for i in range(total)]
    report_path = write_csv_report(ordered_results, output_dir)
    return ordered_results, report_path


def process_single_file(
    input_file: Path,
    output_dir: Path,
    preset,
    output_format: str = "same",
    add_suffix: bool = False,
    suffix: str = "_RADIO",
    engine: str = "dsp",
    ffmpeg_path: str | None = None,
    binaries: FFmpegBinaries | None = None,
    on_stage: Callable[[int, str], None] | None = None,
) -> tuple[FileResult, Path]:
    """Procesa una sola canción a una carpeta de salida y genera/actualiza reporte_radio.csv."""
    src = input_file.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"El archivo no existe: {input_file}")
    if src.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f"Formato no soportado: {src.suffix}")

    out_dir = output_dir.resolve()
    if src.parent == out_dir and not add_suffix and output_format == "same":
        raise ValueError(
            "La carpeta de salida coincide con la del archivo original; "
            "elige otra carpeta o activa el sufijo _RADIO para no sobrescribirlo."
        )

    ffmpeg_bins = binaries or find_ffmpeg_binaries(ffmpeg_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    if engine == "dsp":
        res = process_file_phase2(
            input_path=src,
            input_root=src.parent,
            output_root=out_dir,
            preset=preset,
            output_format=output_format,
            add_suffix=add_suffix,
            suffix=suffix,
            binaries=ffmpeg_bins,
            on_stage=on_stage,
        )
    else:
        res = process_file_phase1(
            input_path=src,
            input_root=src.parent,
            output_root=out_dir,
            preset=preset,
            output_format=output_format,
            add_suffix=add_suffix,
            suffix=suffix,
            binaries=ffmpeg_bins,
        )

    report_path = write_csv_report([res], out_dir)
    return res, report_path
