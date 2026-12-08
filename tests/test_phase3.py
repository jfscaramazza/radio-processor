"""Pruebas automáticas de Fase 3: vista previa A/B igualada en volumen e interfaz PySide6."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from radio_processor.config import get_preset
from radio_processor.ffmpeg_utils import find_ffmpeg_binaries
from radio_processor.gui import RadioProcessorWindow
from radio_processor.metering import measure_file
from radio_processor.preview import generate_ab_preview
from tests.test_phase1 import _generate_pink_noise, _write_wav_pcm16


def test_ab_preview_matches_loudness_between_before_and_after(tmp_path: Path) -> None:
    """Los clips de 15 s Antes y Después quedan igualados en LUFS para comparar solo timbre."""
    binaries = find_ffmpeg_binaries()
    src = tmp_path / "larga.wav"
    _write_wav_pcm16(src, _generate_pink_noise(duration_s=18.0, target_lufs=-25.0, seed=12))

    preset = get_preset("Radio Streaming")
    pair = generate_ab_preview(
        input_path=src,
        preset=preset,
        preview_dir=tmp_path / "preview",
        duration_s=15.0,
        binaries=binaries,
    )

    assert pair.before_wav.is_file()
    assert pair.after_wav.is_file()
    assert 14.5 <= pair.duration_s <= 15.1

    m_before = measure_file(pair.before_wav, binaries)
    m_after = measure_file(pair.after_wav, binaries)
    assert abs(m_before.integrated_lufs - m_after.integrated_lufs) < 0.15
    assert m_before.true_peak_dbtp <= -0.5
    assert m_after.true_peak_dbtp <= -0.5


def test_gui_loads_presets_scans_folder_and_processes_without_freezing(
    tmp_path: Path, monkeypatch
) -> None:
    """La ventana PySide6 carga presets, lista archivos y procesa el lote en segundo plano."""
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)

    app = QApplication.instance() or QApplication([])
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    _write_wav_pcm16(in_dir / "tema_a.wav", _generate_pink_noise(duration_s=4.0, target_lufs=-23.0, seed=1))
    _write_wav_pcm16(in_dir / "tema_b_RADIO.wav", _generate_pink_noise(duration_s=4.0, target_lufs=-20.0, seed=2))

    win = RadioProcessorWindow()
    assert win.preset_combo.count() >= 3
    assert win.preset_combo.currentText() == "Radio Streaming"

    win.input_edit.setText(str(in_dir))
    win.output_edit.setText(str(out_dir))
    win._scan_input_folder()

    assert win.table.rowCount() == 2
    assert win.table.item(0, 1).text() == "pendiente"
    assert win.table.item(1, 1).text() == "pendiente"

    win._start_processing()
    # Esperar eventos Qt hasta que termine el hilo de trabajo
    for _ in range(300):
        QCoreApplication.processEvents()
        if win._batch_thread is None and win.btn_process.isEnabled():
            break
        app.thread().msleep(50)

    assert win.btn_process.isEnabled()
    statuses = {win.table.item(r, 0).text(): win.table.item(r, 1).text() for r in range(2)}
    assert statuses["tema_a.wav"] == "listo"
    assert statuses["tema_b_RADIO.wav"] == "saltado"
    assert (out_dir / "tema_a.wav").is_file()
    assert (out_dir / "reporte_radio.csv").is_file()
    assert win.btn_open_csv.isEnabled()
    win.close()
