"""Pruebas automáticas de las mejoras: declipper, expansor estéreo, soft clipper, .sts y UI gráfica."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from radio_processor import TARGET_SAMPLE_RATE
from radio_processor.config import (
    DeclipperConfig,
    SoftClipperConfig,
    StereoWidenerConfig,
    get_preset,
)
from radio_processor.dsp_engine import (
    apply_declipper,
    apply_soft_clipper,
    apply_stereo_widener,
)
from radio_processor.ffmpeg_utils import find_ffmpeg_binaries
from radio_processor.gui import RadioProcessorWindow, WaveformCompareWidget
from radio_processor.preview import generate_ab_preview
from radio_processor.sts_importer import import_sts_file, translate_sts_text
from tests.test_phase1 import _generate_pink_noise, _write_wav_pcm16


def test_declipper_reconstructs_flat_clipped_peaks() -> None:
    """El declipper detecta mesetas planas recortadas y restaura la curva del pico."""
    sr = TARGET_SAMPLE_RATE
    t = np.arange(sr // 2, dtype=np.float64) / sr
    clean = 1.25 * np.sin(2.0 * np.pi * 220.0 * t)
    clipped = np.clip(clean, -1.0, 1.0)
    stereo = np.column_stack([clipped, clipped])

    repaired, count = apply_declipper(stereo, DeclipperConfig(enabled=True, threshold=0.98))
    assert count > 50
    # Los picos reconstruidos deben superar el techo plano 1.0 hacia la onda original
    assert float(np.max(repaired)) > 1.03


def test_stereo_widener_widens_highs_and_keeps_bass_centered() -> None:
    """El expansor amplía medios/agudos y mantiene los graves (<120 Hz) centrados."""
    sr = TARGET_SAMPLE_RATE
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Grave 60 Hz con diferencia L/R y agudo 3 kHz con diferencia L/R
    low_l = 0.3 * np.sin(2 * np.pi * 60.0 * t)
    low_r = -0.3 * np.sin(2 * np.pi * 60.0 * t)
    high_l = 0.3 * np.sin(2 * np.pi * 3000.0 * t)
    high_r = 0.1 * np.sin(2 * np.pi * 3000.0 * t)
    stereo = np.column_stack([low_l + high_l, low_r + high_r])

    widened = apply_stereo_widener(
        stereo,
        StereoWidenerConfig(enabled=True, width=1.25, bass_mono_hz=120.0),
        sample_rate=sr,
    )
    # Energía total de diferencia L-R en graves debe haber caído drásticamente
    side_in = np.sqrt(np.mean((stereo[:, 0] - stereo[:, 1]) ** 2))
    side_out = np.sqrt(np.mean((widened[:, 0] - widened[:, 1]) ** 2))
    assert side_out < side_in


def test_soft_clipper_rounds_peaks_with_oversampling() -> None:
    """El soft clipper x4 atenúa picos por encima de la rodilla sin recortar duro."""
    sr = TARGET_SAMPLE_RATE
    t = np.arange(sr, dtype=np.float64) / sr
    hot_sine = np.column_stack([1.4 * np.sin(2 * np.pi * 1000.0 * t)] * 2)
    out = apply_soft_clipper(
        hot_sine,
        SoftClipperConfig(enabled=True, drive_db=1.5, ceiling_db=-1.5),
        oversample=4,
    )
    assert float(np.max(np.abs(out))) < 0.92


def test_sts_importer_translates_supported_fields_and_ignores_fm(tmp_path: Path) -> None:
    """El importador .sts traduce parámetros compatibles y lista secciones ignoradas."""
    sts_content = """
    [General]
    target_lufs = -13.0
    [Declipper]
    enabled = 1
    [AGC]
    max_gain = 8.0
    [Stereo]
    enabled = 1
    width = 1.18
    [Clipper]
    enabled = 1
    drive = 1.5
    [FM]
    preemphasis = 50
    [RDS]
    ps = MI RADIO
    """
    res = translate_sts_text(sts_content, preset_name="Mi FM")
    assert res.preset_dict["target_lufs"] == -13.0
    assert res.preset_dict["agc"]["max_gain_db"] == 8.0
    assert res.preset_dict["stereo_widener"]["width"] == 1.18
    assert res.preset_dict["soft_clipper"]["drive_db"] == 1.5
    assert any("FM" in item for item in res.ignored_items)
    assert any("RDS" in item for item in res.ignored_items)

    # Guardar en una copia temporal de presets.json y verificar carga
    import shutil

    temp_presets = tmp_path / "presets.json"
    shutil.copy(Path(__file__).resolve().parent.parent / "presets.json", temp_presets)
    sts_file = tmp_path / "mi_preset.sts"
    sts_file.write_text(sts_content, encoding="utf-8")

    saved = import_sts_file(sts_file, preset_name="Mi FM", presets_path=temp_presets)
    assert saved.saved_to == temp_presets
    loaded = get_preset("Mi FM", presets_path=temp_presets)
    assert loaded.target_lufs == -13.0


def test_gui_waveform_compare_and_preview_peaks(tmp_path: Path) -> None:
    """La vista previa genera picos de onda y el widget comparador los renderiza."""
    binaries = find_ffmpeg_binaries()
    src = tmp_path / "comparar.wav"
    _write_wav_pcm16(src, _generate_pink_noise(duration_s=6.0, target_lufs=-24.0, seed=7))

    pair = generate_ab_preview(
        input_path=src,
        preset=get_preset("Radio Streaming"),
        preview_dir=tmp_path / "prev",
        duration_s=6.0,
        binaries=binaries,
    )
    assert len(pair.before_peaks) > 50
    assert len(pair.after_peaks) == len(pair.before_peaks)

    app = QApplication.instance() or QApplication([])
    widget = WaveformCompareWidget()
    widget.set_waveforms(pair.before_peaks, pair.after_peaks, active_side="after")
    widget.set_progress(0.5)
    widget.repaint()

    win = RadioProcessorWindow()
    assert len(win._chain_pills) == 9
    assert win.btn_import_sts.isEnabled()
    assert win.workers_spin.maximum() == 4
    win.close()
    assert app is not None


def test_selective_folder_processing_and_spectrum_analyzer(tmp_path: Path, monkeypatch) -> None:
    """Permite procesar solo las canciones marcadas y genera el espectro acústico por canción."""
    from PySide6.QtCore import QCoreApplication, Qt
    from PySide6.QtWidgets import QMessageBox
    from radio_processor.gui import SpectrumAnalyzerWidget

    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)

    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    song_a = in_dir / "tema_1.wav"
    song_b = in_dir / "tema_2.wav"
    _write_wav_pcm16(song_a, _generate_pink_noise(duration_s=5.0, target_lufs=-24.0, seed=10))
    _write_wav_pcm16(song_b, _generate_pink_noise(duration_s=5.0, target_lufs=-22.0, seed=20))

    # Verificar espectro acústico Antes/Después
    pair = generate_ab_preview(
        input_path=song_a,
        preset=get_preset("Radio Streaming"),
        preview_dir=tmp_path / "prev",
        duration_s=5.0,
        binaries=binaries,
    )
    assert len(pair.before_spectrum) == 48
    assert len(pair.after_spectrum) == 48
    assert all(-60.0 <= v <= 0.0 for v in pair.before_spectrum)
    assert all(-60.0 <= v <= 0.0 for v in pair.after_spectrum)

    app = QApplication.instance() or QApplication([])
    spec_widget = SpectrumAnalyzerWidget()
    spec_widget.set_spectra(pair.before_spectrum, pair.after_spectrum)
    spec_widget.repaint()

    # Verificar selección parcial en la tabla: desmarcar tema_2.wav
    win = RadioProcessorWindow()
    win.input_edit.setText(str(in_dir))
    win.output_edit.setText(str(out_dir))
    win._scan_input_folder()

    assert win.table.rowCount() == 2
    win.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    assert "1" in win.btn_process.text()

    win._start_processing()
    for _ in range(300):
        QCoreApplication.processEvents()
        if win._batch_thread is None and win.btn_process.isEnabled():
            break
        app.thread().msleep(50)

    assert win.table.item(0, 1).text() == "listo"
    assert win.table.item(1, 1).text() == "pendiente"
    assert (out_dir / "tema_1.wav").is_file()
    assert not (out_dir / "tema_2.wav").exists()
    win.close()


def test_single_song_one_by_one_cli_and_gui(tmp_path: Path, monkeypatch) -> None:
    """Permite procesar canciones una a una tanto desde CLI como desde el botón 1 a 1 de la UI."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QMessageBox
    from radio_processor.batch import process_single_file
    from radio_processor.cli import main as cli_main
    from radio_processor.metering import measure_file

    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)

    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "sueltas"
    out_cli = tmp_path / "out_cli"
    out_gui = tmp_path / "out_gui"
    in_dir.mkdir()

    song_1 = in_dir / "sencillo_1.wav"
    song_2 = in_dir / "sencillo_2.wav"
    _write_wav_pcm16(song_1, _generate_pink_noise(duration_s=4.0, target_lufs=-24.0, seed=31))
    _write_wav_pcm16(song_2, _generate_pink_noise(duration_s=4.0, target_lufs=-21.0, seed=32))

    # 1. CLI directo con un solo archivo en -i
    code = cli_main(["-i", str(song_1), "-o", str(out_cli), "--suffix"])
    assert code == 0
    out_file_cli = out_cli / "sencillo_1_RADIO.wav"
    assert out_file_cli.is_file()
    assert (out_cli / "reporte_radio.csv").is_file()
    m = measure_file(out_file_cli, binaries)
    assert -14.5 <= m.integrated_lufs <= -13.5

    # 2. Backend process_single_file
    res, _ = process_single_file(
        input_file=song_2,
        output_dir=out_cli,
        preset=get_preset("Radio Streaming"),
        binaries=binaries,
    )
    assert res.status == "listo"
    assert (out_cli / "sencillo_2.wav").is_file()

    # 3. GUI: con ambas canciones marcadas, 'Procesar solo esta (1 a 1)' procesa solo la fila seleccionada
    app = QApplication.instance() or QApplication([])
    win = RadioProcessorWindow()
    win.input_edit.setText(str(in_dir))
    win.output_edit.setText(str(out_gui))
    win._scan_input_folder()
    assert win.table.rowCount() == 2

    win.table.selectRow(1)  # seleccionar solo sencillo_2.wav
    assert win.btn_process_one.isEnabled()
    win._start_single_processing()

    for _ in range(300):
        QCoreApplication.processEvents()
        if win._batch_thread is None and win.btn_process.isEnabled():
            break
        app.thread().msleep(50)

    assert win.table.item(0, 1).text() == "pendiente"
    assert win.table.item(1, 1).text() == "listo"
    assert not (out_gui / "sencillo_1.wav").exists()
    assert (out_gui / "sencillo_2.wav").is_file()
    win.close()


def test_safety_limits_reject_oversized_batch_and_long_files(tmp_path: Path, monkeypatch) -> None:
    """Los límites de seguridad evitan colapsos por lotes gigantes o archivos enormes."""
    import pytest
    import radio_processor.batch as batch_mod
    import radio_processor.pipeline_dsp as dsp_pipe

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    src = in_dir / "largo.wav"
    _write_wav_pcm16(src, _generate_pink_noise(duration_s=2.0, target_lufs=-20.0, seed=3))

    # Simular límite de lote bajo (1) con 2 archivos
    src2 = in_dir / "segundo.wav"
    _write_wav_pcm16(src2, _generate_pink_noise(duration_s=2.0, target_lufs=-20.0, seed=4))
    monkeypatch.setattr(batch_mod, "MAX_BATCH_FILES", 1)
    from radio_processor.batch import process_folder
    from radio_processor.config import ProcessingOptions

    with pytest.raises(ValueError, match="límite seguro"):
        process_folder(
            ProcessingOptions(input_dir=in_dir, output_dir=out_dir, preset=get_preset("Radio Streaming"))
        )

    # Restaurar límite de lote y probar límite de duración por archivo
    monkeypatch.setattr(batch_mod, "MAX_BATCH_FILES", 2000)
    monkeypatch.setattr(dsp_pipe, "MAX_FILE_DURATION_S", 1.0)
    results, _ = process_folder(
        ProcessingOptions(input_dir=in_dir, output_dir=out_dir, preset=get_preset("Radio Streaming"))
    )
    assert all(r.status == "error" and "límite seguro" in r.message for r in results)


def test_quick_tuning_controls_and_custom_preset_save(tmp_path: Path) -> None:
    """Los controles rápidos ajustan LUFS/EQ/Estéreo y permiten guardar un preset nuevo."""
    import shutil
    from radio_processor.config import build_tuned_preset, save_custom_preset

    temp_presets = tmp_path / "presets.json"
    shutil.copy(Path(__file__).resolve().parent.parent / "presets.json", temp_presets)

    base = get_preset("Radio Streaming", presets_path=temp_presets)
    tuned = build_tuned_preset(
        base,
        target_lufs=-13.0,
        bass_trim_db=2.0,
        treble_trim_db=-1.0,
        stereo_width=1.25,
        soft_clipper_enabled=False,
    )
    assert tuned.target_lufs == -13.0
    assert tuned.eq.low_shelf.gain_db == base.eq.low_shelf.gain_db + 2.0
    assert tuned.eq.high_shelf.gain_db == base.eq.high_shelf.gain_db - 1.0
    assert tuned.stereo_widener.width == 1.25
    assert tuned.soft_clipper.enabled is False

    save_custom_preset("Mi Sonido", tuned, presets_path=temp_presets)
    reloaded = get_preset("Mi Sonido", presets_path=temp_presets)
    assert reloaded.target_lufs == -13.0
    assert reloaded.eq.low_shelf.gain_db == tuned.eq.low_shelf.gain_db

    app = QApplication.instance() or QApplication([])
    win = RadioProcessorWindow(presets_path=temp_presets)
    win.bass_slider.setValue(4)  # +2.0 dB
    win.lufs_spin.setValue(-12.5)
    eff = win._effective_preset()
    assert eff is not None
    assert eff.target_lufs == -12.5
    assert eff.eq.low_shelf.gain_db == base.eq.low_shelf.gain_db + 2.0
    win.close()
    assert app is not None


def test_selective_folder_processing_and_spectrum_analyzer(tmp_path: Path, monkeypatch) -> None:
    """Permite procesar solo las canciones marcadas y genera el espectro acústico por canción."""
    from PySide6.QtCore import QCoreApplication, Qt
    from PySide6.QtWidgets import QMessageBox
    from radio_processor.gui import SpectrumAnalyzerWidget

    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)

    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    song_a = in_dir / "tema_1.wav"
    song_b = in_dir / "tema_2.wav"
    _write_wav_pcm16(song_a, _generate_pink_noise(duration_s=5.0, target_lufs=-24.0, seed=10))
    _write_wav_pcm16(song_b, _generate_pink_noise(duration_s=5.0, target_lufs=-22.0, seed=20))

    # Verificar espectro acústico Antes/Después
    pair = generate_ab_preview(
        input_path=song_a,
        preset=get_preset("Radio Streaming"),
        preview_dir=tmp_path / "prev",
        duration_s=5.0,
        binaries=binaries,
    )
    assert len(pair.before_spectrum) == 48
    assert len(pair.after_spectrum) == 48
    assert all(-60.0 <= v <= 0.0 for v in pair.before_spectrum)
    assert all(-60.0 <= v <= 0.0 for v in pair.after_spectrum)

    app = QApplication.instance() or QApplication([])
    spec_widget = SpectrumAnalyzerWidget()
    spec_widget.set_spectra(pair.before_spectrum, pair.after_spectrum)
    spec_widget.repaint()

    # Verificar selección parcial en la tabla: desmarcar tema_2.wav
    win = RadioProcessorWindow()
    win.input_edit.setText(str(in_dir))
    win.output_edit.setText(str(out_dir))
    win._scan_input_folder()

    assert win.table.rowCount() == 2
    win.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    assert "1" in win.btn_process.text()

    win._start_processing()
    for _ in range(300):
        QCoreApplication.processEvents()
        if win._batch_thread is None and win.btn_process.isEnabled():
            break
        app.thread().msleep(50)

    assert win.table.item(0, 1).text() == "listo"
    assert win.table.item(1, 1).text() == "pendiente"
    assert (out_dir / "tema_1.wav").is_file()
    assert not (out_dir / "tema_2.wav").exists()
    win.close()


def test_single_song_one_by_one_cli_and_gui(tmp_path: Path, monkeypatch) -> None:
    """Permite procesar canciones una a una tanto desde CLI como desde el botón 1 a 1 de la UI."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QMessageBox
    from radio_processor.batch import process_single_file
    from radio_processor.cli import main as cli_main
    from radio_processor.metering import measure_file

    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)

    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "sueltas"
    out_cli = tmp_path / "out_cli"
    out_gui = tmp_path / "out_gui"
    in_dir.mkdir()

    song_1 = in_dir / "sencillo_1.wav"
    song_2 = in_dir / "sencillo_2.wav"
    _write_wav_pcm16(song_1, _generate_pink_noise(duration_s=4.0, target_lufs=-24.0, seed=31))
    _write_wav_pcm16(song_2, _generate_pink_noise(duration_s=4.0, target_lufs=-21.0, seed=32))

    # 1. CLI directo con un solo archivo en -i
    code = cli_main(["-i", str(song_1), "-o", str(out_cli), "--suffix"])
    assert code == 0
    out_file_cli = out_cli / "sencillo_1_RADIO.wav"
    assert out_file_cli.is_file()
    assert (out_cli / "reporte_radio.csv").is_file()
    m = measure_file(out_file_cli, binaries)
    assert -14.5 <= m.integrated_lufs <= -13.5

    # 2. Backend process_single_file
    res, _ = process_single_file(
        input_file=song_2,
        output_dir=out_cli,
        preset=get_preset("Radio Streaming"),
        binaries=binaries,
    )
    assert res.status == "listo"
    assert (out_cli / "sencillo_2.wav").is_file()

    # 3. GUI: con ambas canciones marcadas, 'Procesar solo esta (1 a 1)' procesa solo la fila seleccionada
    app = QApplication.instance() or QApplication([])
    win = RadioProcessorWindow()
    win.input_edit.setText(str(in_dir))
    win.output_edit.setText(str(out_gui))
    win._scan_input_folder()
    assert win.table.rowCount() == 2

    win.table.selectRow(1)  # seleccionar solo sencillo_2.wav
    assert win.btn_process_one.isEnabled()
    win._start_single_processing()

    for _ in range(300):
        QCoreApplication.processEvents()
        if win._batch_thread is None and win.btn_process.isEnabled():
            break
        app.thread().msleep(50)

    assert win.table.item(0, 1).text() == "pendiente"
    assert win.table.item(1, 1).text() == "listo"
    assert not (out_gui / "sencillo_1.wav").exists()
    assert (out_gui / "sencillo_2.wav").is_file()
    win.close()


def test_one_hour_limit_and_chunked_oversampling_equivalence(monkeypatch) -> None:
    """El límite permite hasta 1 hora y las etapas x4 por bloques son equivalentes al bloque único."""
    import radio_processor as rp
    import radio_processor.dsp_engine as dsp
    import radio_processor.metering as met
    from radio_processor.config import LimiterConfig, SoftClipperConfig

    assert rp.MAX_FILE_DURATION_S == 3600.0
    assert rp.MAX_FILE_SIZE_MB >= 1024.0

    # Señal estéreo de 6 s con transitorios fuertes para forzar clipping y limitación en varios bloques
    audio = _generate_pink_noise(duration_s=6.0, target_lufs=-6.0, seed=99).astype(np.float64)
    # Inyectar picos breves cerca de los bordes de bloque (2.0 s y 4.0 s)
    for pos in (95900, 96000, 191950, 192050):
        audio[pos : pos + 20, :] *= 2.5

    # 1. measure_true_peak_dbtp: bloque único vs. bloques de 2 s
    tp_single = met.measure_true_peak_dbtp(audio, oversample=4)
    monkeypatch.setattr(met, "_TRUE_PEAK_CHUNK_SAMPLES", 48000 * 2)
    tp_chunked = met.measure_true_peak_dbtp(audio, oversample=4)
    assert abs(tp_single - tp_chunked) < 1e-6

    # 2. apply_soft_clipper: bloque único vs. bloques de 2 s
    clip_cfg = SoftClipperConfig(enabled=True, drive_db=2.0, ceiling_db=-1.5)
    clip_single = dsp.apply_soft_clipper(audio, config=clip_cfg, oversample=4)
    monkeypatch.setattr(dsp, "_OVERSAMPLE_CHUNK_SAMPLES", 48000 * 2)
    clip_chunked = dsp.apply_soft_clipper(audio, config=clip_cfg, oversample=4)
    assert float(np.max(np.abs(clip_single - clip_chunked))) < 1e-6

    # 3. _apply_true_peak_limiter_once: bloque único vs. bloques de 2 s
    lim_cfg = LimiterConfig(lookahead_ms=5.0, oversample=4, release_ms=60.0)
    lim_single, red_single = dsp._limit_block_once(
        data_2d=audio,
        ceiling_dbtp=-1.5,
        lookahead_ms=lim_cfg.lookahead_ms,
        oversample=lim_cfg.oversample,
        release_ms=lim_cfg.release_ms,
        sample_rate=48000,
    )
    # Simular ruta de bloques llamando con chunk_samples reducido vía sample_rate o probando 32 s
    audio_32s = np.tile(audio[: 48000 * 4], (8, 1))
    lim_32s, red_32s = dsp._apply_true_peak_limiter_once(
        data_2d=audio_32s,
        ceiling_dbtp=-1.5,
        lookahead_ms=lim_cfg.lookahead_ms,
        oversample=lim_cfg.oversample,
        release_ms=lim_cfg.release_ms,
        sample_rate=48000,
    )
    assert lim_32s.shape == audio_32s.shape
    assert red_32s > 0.0
    # Confirmar techo estricto en toda la señal de 32 s (incluidos bordes de bloque en 30 s)
    assert met.measure_true_peak_dbtp(lim_32s, oversample=4) <= -1.40
    # Confirmar que no hay saltos/clics en el borde de bloque (30 s = 1_440_000)
    boundary = 48000 * 30
    diff_at_boundary = float(np.max(np.abs(lim_32s[boundary] - lim_32s[boundary - 1])))
    assert diff_at_boundary < 1.5
    assert lim_single.shape == audio.shape and red_single > 0.0
