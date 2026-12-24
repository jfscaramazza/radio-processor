"""Interfaz gráfica moderna en PySide6 con selección por archivo, comparador de onda y analizador de espectro acústico."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import (
    DEFAULT_SUFFIX,
    MAX_BATCH_FILES,
    MAX_PARALLEL_WORKERS,
    MAX_PREVIEW_CACHE,
    SUPPORTED_INPUT_EXTENSIONS,
    __version__,
)
from .batch import discover_audio_files, process_folder
from .config import (
    FileResult,
    Preset,
    ProcessingOptions,
    build_tuned_preset,
    ensure_editable_presets_file,
    get_assets_dir,
    load_presets,
    save_custom_preset,
)
from .ffmpeg_utils import find_ffmpeg_binaries
from .preview import PreviewPair, generate_ab_preview
from .sts_importer import import_sts_file

_OUTPUT_FORMATS: list[tuple[str, str]] = [
    ("Mismo formato", "same"),
    ("WAV 48 kHz / 24 bit", "wav"),
    ("FLAC (sin pérdida)", "flac"),
    ("MP3 320 kbps", "mp3"),
]

_STATUS_COLORS: dict[str, tuple[str, str]] = {
    "pendiente": ("#cbd5e1", "#1e293b"),
    "procesando": ("#38bdf8", "#0c4a6e"),
    "listo": ("#34d399", "#064e3b"),
    "saltado": ("#fbbf24", "#451a03"),
    "error": ("#f87171", "#450a0a"),
}

_DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #090e1a;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #11192c;
    border: 1px solid #26344d;
    border-radius: 10px;
    margin-top: 10px;
    padding: 12px 12px 10px 12px;
    font-weight: 600;
    color: #38bdf8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 8px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0b1220;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 9px;
    color: #f8fafc;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #22d3ee;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 12px;
    color: #f1f5f9;
    font-weight: 500;
}
QPushButton:hover:enabled {
    background-color: #293548;
    border-color: #38bdf8;
}
QPushButton:disabled {
    background-color: #111827;
    color: #475569;
    border-color: #1e293b;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #22d3ee;
    border: 2px solid #0f172a;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}
QTableWidget {
    background-color: #0b1220;
    alternate-background-color: #10192b;
    border: 1px solid #26344d;
    border-radius: 8px;
    gridline-color: #1a2438;
    selection-background-color: #134e6f;
}
QHeaderView::section {
    background-color: #162136;
    color: #94a3b8;
    border: none;
    border-bottom: 1px solid #26344d;
    padding: 6px 8px;
    font-weight: 600;
}
QProgressBar {
    background-color: #0b1220;
    border: 1px solid #26344d;
    border-radius: 6px;
    text-align: center;
    color: #f8fafc;
    min-height: 18px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #06b6d4, stop:0.5 #3b82f6, stop:1 #8b5cf6);
    border-radius: 5px;
}
QSplitter::handle {
    background-color: #1e293b;
    width: 4px;
}
"""


class WaveformCompareWidget(QWidget):
    """Dibuja la forma de onda Antes vs Después con cursor en vivo y clic para saltar."""

    seek_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(130)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._before_peaks: tuple[float, ...] = ()
        self._after_peaks: tuple[float, ...] = ()
        self._progress: float = 0.0
        self._active_side: str = "after"

    def set_waveforms(
        self,
        before_peaks: tuple[float, ...],
        after_peaks: tuple[float, ...],
        active_side: str = "after",
    ) -> None:
        self._before_peaks = before_peaks
        self._after_peaks = after_peaks
        self._active_side = active_side
        self.update()

    def set_progress(self, fraction: float) -> None:
        self._progress = max(0.0, min(1.0, fraction))
        self.update()

    def clear(self) -> None:
        self._before_peaks = ()
        self._after_peaks = ()
        self._progress = 0.0
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._before_peaks and self.width() > 0:
            frac = max(0.0, min(1.0, event.position().x() / float(self.width())))
            self.seek_requested.emit(frac)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())

        painter.setBrush(QColor("#070c17"))
        painter.setPen(QPen(QColor("#26344d"), 1))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8.0, 8.0)

        mid_y = h / 2.0
        painter.setPen(QPen(QColor("#1e293b"), 1))
        painter.drawLine(8, int(mid_y), int(w) - 8, int(mid_y))

        if not self._before_peaks or not self._after_peaks:
            painter.setPen(QColor("#64748b"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Forma de onda A/B\nSelecciona una canción y pulsa Analizar o Escuchar",
            )
            return

        n = min(len(self._before_peaks), len(self._after_peaks))
        bar_w = max(1.5, (w - 16.0) / n)
        half_track = (h / 2.0) - 10.0

        before_color = QColor("#f59e0b") if self._active_side == "before" else QColor("#926217")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(before_color)
        for i in range(n):
            amp = max(0.04, self._before_peaks[i]) * half_track
            x = 8.0 + i * bar_w
            painter.drawRect(QRectF(x, mid_y - amp - 2.0, max(1.0, bar_w - 0.8), amp))

        after_color = QColor("#22d3ee") if self._active_side == "after" else QColor("#155e75")
        painter.setBrush(after_color)
        for i in range(n):
            amp = max(0.04, self._after_peaks[i]) * half_track
            x = 8.0 + i * bar_w
            painter.drawRect(QRectF(x, mid_y + 2.0, max(1.0, bar_w - 0.8), amp))

        small_font = QFont(painter.font())
        small_font.setPointSize(10)
        painter.setFont(small_font)
        painter.setPen(QColor("#fbbf24"))
        painter.drawText(10, 15, "ANTES (Original)")
        painter.setPen(QColor("#22d3ee"))
        painter.drawText(10, int(h) - 6, "DESPUÉS (Procesado)")

        cursor_x = 8.0 + self._progress * (w - 16.0)
        painter.setPen(QPen(QColor("#10b981"), 2))
        painter.drawLine(int(cursor_x), 4, int(cursor_x), int(h) - 4)


class SpectrumAnalyzerWidget(QWidget):
    """Analizador de espectro acústico logarítmico (25 Hz – 18 kHz) Antes vs. Después."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(130)
        self._before_spec: tuple[float, ...] = ()
        self._after_spec: tuple[float, ...] = ()

    def set_spectra(
        self,
        before_spectrum: tuple[float, ...],
        after_spectrum: tuple[float, ...],
    ) -> None:
        self._before_spec = before_spectrum
        self._after_spec = after_spectrum
        self.update()

    def clear(self) -> None:
        self._before_spec = ()
        self._after_spec = ()
        self.update()

    @staticmethod
    def _freq_to_x(freq: float, left: float, plot_w: float) -> float:
        lo = math.log10(25.0)
        hi = math.log10(18000.0)
        frac = (math.log10(max(25.0, min(18000.0, freq))) - lo) / (hi - lo)
        return left + frac * plot_w

    @staticmethod
    def _db_to_y(db: float, top: float, plot_h: float) -> float:
        clamped = max(-60.0, min(0.0, db))
        frac = (0.0 - clamped) / 60.0
        return top + frac * plot_h

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())

        painter.setBrush(QColor("#070c17"))
        painter.setPen(QPen(QColor("#26344d"), 1))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8.0, 8.0)

        left, right, top, bottom = 34.0, 12.0, 18.0, 20.0
        plot_w = max(20.0, w - left - right)
        plot_h = max(20.0, h - top - bottom)

        small_font = QFont(painter.font())
        small_font.setPointSize(9)
        painter.setFont(small_font)

        # Rejilla horizontal en dB
        for db in (-10, -20, -30, -40, -50):
            y = self._db_to_y(db, top, plot_h)
            painter.setPen(QPen(QColor("#162136"), 1))
            painter.drawLine(int(left), int(y), int(left + plot_w), int(y))
            painter.setPen(QColor("#64748b"))
            painter.drawText(4, int(y) + 3, f"{db}")

        # Rejilla vertical logarítmica de frecuencias
        freq_marks = [
            (30.0, "30"),
            (60.0, "60"),
            (120.0, "120"),
            (250.0, "250"),
            (500.0, "500"),
            (1000.0, "1k"),
            (2500.0, "2.5k"),
            (6000.0, "6k"),
            (10000.0, "10k"),
            (16000.0, "16k"),
        ]
        for freq, lbl in freq_marks:
            x = self._freq_to_x(freq, left, plot_w)
            is_xover = freq in (120.0, 6000.0)
            painter.setPen(QPen(QColor("#1f2d47" if is_xover else "#131d30"), 1))
            painter.drawLine(int(x), int(top), int(x), int(top + plot_h))
            painter.setPen(QColor("#64748b"))
            painter.drawText(int(x) - 10, int(h) - 5, lbl)

        if not self._before_spec or not self._after_spec:
            painter.setPen(QColor("#64748b"))
            painter.drawText(
                QRectF(left, top, plot_w, plot_h),
                Qt.AlignmentFlag.AlignCenter,
                "Analizador de Espectro Acústico (25 Hz – 18 kHz)",
            )
            return

        n = min(len(self._before_spec), len(self._after_spec))
        xs = [left + (i / max(1, n - 1)) * plot_w for i in range(n)]

        # Curva DESPUÉS rellena con degradado cian
        after_path = QPainterPath()
        after_path.moveTo(xs[0], top + plot_h)
        for i in range(n):
            after_path.lineTo(xs[i], self._db_to_y(self._after_spec[i], top, plot_h))
        after_path.lineTo(xs[-1], top + plot_h)
        after_path.closeSubpath()

        fill_grad = QLinearGradient(0, top, 0, top + plot_h)
        fill_grad.setColorAt(0.0, QColor(34, 211, 238, 95))
        fill_grad.setColorAt(1.0, QColor(34, 211, 238, 10))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill_grad)
        painter.drawPath(after_path)

        # Línea DESPUÉS (cian brillante)
        after_line = QPainterPath()
        after_line.moveTo(QPointF(xs[0], self._db_to_y(self._after_spec[0], top, plot_h)))
        for i in range(1, n):
            after_line.lineTo(QPointF(xs[i], self._db_to_y(self._after_spec[i], top, plot_h)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#22d3ee"), 2.0))
        painter.drawPath(after_line)

        # Línea ANTES (ámbar)
        before_line = QPainterPath()
        before_line.moveTo(QPointF(xs[0], self._db_to_y(self._before_spec[0], top, plot_h)))
        for i in range(1, n):
            before_line.lineTo(QPointF(xs[i], self._db_to_y(self._before_spec[i], top, plot_h)))
        painter.setPen(QPen(QColor("#f59e0b"), 1.6, Qt.PenStyle.DashLine))
        painter.drawPath(before_line)

        # Leyenda superior derecha
        painter.setPen(QColor("#fbbf24"))
        painter.drawText(int(w - 155), 14, "--- Antes")
        painter.setPen(QColor("#22d3ee"))
        painter.drawText(int(w - 90), 14, "─── Después")


class BatchWorker(QObject):
    """Ejecuta el procesamiento por lotes en un hilo secundario sin congelar la UI."""

    file_started = Signal(int, str)
    file_stage = Signal(int, str, int, str)
    file_finished = Signal(int, int, object)
    batch_finished = Signal(object, str)
    batch_failed = Signal(str)

    def __init__(
        self,
        options: ProcessingOptions,
        selected_files: list[Path],
        row_lookup: dict[Path, int],
    ) -> None:
        super().__init__()
        self._options = options
        self._selected_files = selected_files
        self._row_lookup = row_lookup
        self._cancel_event = threading.Event()
        self._completed = 0
        self._lock = threading.Lock()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            def _on_start(_idx: int, path: Path) -> None:
                row = self._row_lookup.get(path, -1)
                self.file_started.emit(row, path.name)

            def _on_stage(_idx: int, path: Path, pct: int, stage: str) -> None:
                row = self._row_lookup.get(path, -1)
                self.file_stage.emit(row, path.name, pct, stage)

            def _on_done(_done: int, _total: int, res: FileResult) -> None:
                with self._lock:
                    self._completed += 1
                    done_count = self._completed
                row = self._row_lookup.get(res.input_path, -1)
                self.file_finished.emit(row, done_count, res)

            results, report_path = process_folder(
                options=self._options,
                on_file_done=_on_done,
                on_file_start=_on_start,
                on_file_stage=_on_stage,
                cancel_event=self._cancel_event,
                files_override=self._selected_files,
            )
            self.batch_finished.emit(results, str(report_path))
        except Exception as exc:
            self.batch_failed.emit(str(exc))


class PreviewWorker(QObject):
    """Genera los clips de 15 s Antes/Después, forma de onda y espectro en segundo plano."""

    ready = Signal(str, object)
    failed = Signal(str)

    def __init__(self, input_path: Path, preset: Preset, preview_dir: Path) -> None:
        super().__init__()
        self._input_path = input_path
        self._preset = preset
        self._preview_dir = preview_dir

    def run(self) -> None:
        try:
            pair = generate_ab_preview(
                input_path=self._input_path,
                preset=self._preset,
                preview_dir=self._preview_dir,
                duration_s=15.0,
            )
            self.ready.emit(str(self._input_path), pair)
        except Exception as exc:
            self.failed.emit(str(exc))


class RadioProcessorWindow(QMainWindow):
    """Ventana principal moderna de Radio Processor."""

    def __init__(self, presets_path: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"Radio Processor v{__version__} — Suite Broadcast Offline")
        self.resize(1120, 860)
        self.setAcceptDrops(True)
        self.setStyleSheet(_DARK_STYLESHEET)

        assets = get_assets_dir()
        icon_file = assets / "icon.png"
        if icon_file.is_file():
            self.setWindowIcon(QIcon(str(icon_file)))

        self._presets_path = presets_path
        self._presets: dict[str, Preset] = {}
        self._default_preset_name = ""
        self._files: list[Path] = []
        self._active_batch_total = 0

        self._batch_thread: QThread | None = None
        self._batch_worker: BatchWorker | None = None
        self._last_report_path: Path | None = None

        self._preview_tmp = tempfile.TemporaryDirectory(prefix="radio_gui_preview_")
        self._preview_cache: dict[tuple[str, str], PreviewPair] = {}
        self._preview_thread: QThread | None = None
        self._preview_worker: PreviewWorker | None = None
        self._pending_preview_action: str | None = None  # "before", "after", or "analyze"
        self._current_preview_pair: PreviewPair | None = None

        self._player = QMediaPlayer(self)
        self._audio_output = QAudioOutput(self)
        self._audio_output.setVolume(1.0)
        self._player.setAudioOutput(self._audio_output)
        self._player.positionChanged.connect(self._on_player_position)
        self._player.durationChanged.connect(self._on_player_duration)
        self._player.playbackStateChanged.connect(self._on_player_state_changed)

        self._chain_pills: dict[str, QLabel] = {}
        self._build_ui()
        self._reload_presets()
        self._check_ffmpeg_banner()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(8)
        root.setContentsMargins(14, 12, 14, 10)

        # Cabecera gráfica con logo moderno y KPIs
        header = QFrame()
        header.setStyleSheet(
            "QFrame { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
            "stop:0 #0f172a, stop:0.6 #172554, stop:1 #0e293d); "
            "border: 1px solid #26344d; border-radius: 10px; }"
        )
        header_row = QHBoxLayout(header)
        header_row.setContentsMargins(14, 9, 14, 9)

        logo_label = QLabel()
        logo_png = get_assets_dir() / "icon.png"
        if logo_png.is_file():
            pix = QPixmap(str(logo_png)).scaled(
                44, 44, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            logo_label.setPixmap(pix)
        logo_label.setStyleSheet("border: none; background: transparent;")
        header_row.addWidget(logo_label)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_lbl = QLabel("Radio Processor")
        title_lbl.setStyleSheet(
            "font-size: 19px; font-weight: 800; color: #f8fafc; border: none; background: transparent;"
        )
        sub_lbl = QLabel(
            "Estudio Broadcast Offline · Declipper · AGC · EQ · Multibanda 5B · Estéreo · True-Peak"
        )
        sub_lbl.setStyleSheet(
            "font-size: 11px; color: #94a3b8; border: none; background: transparent;"
        )
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)
        header_row.addLayout(title_col, stretch=1)

        self.sel_count_badge = QLabel("0 seleccionadas")
        self.sel_count_badge.setStyleSheet(
            "background-color: #064e3b; color: #34d399; border: 1px solid #059669; "
            "border-radius: 10px; padding: 4px 10px; font-weight: 700; font-size: 11px;"
        )
        header_row.addWidget(self.sel_count_badge)

        ver_badge = QLabel(f"v{__version__}")
        ver_badge.setStyleSheet(
            "background-color: #164e63; color: #22d3ee; border: 1px solid #0891b2; "
            "border-radius: 10px; padding: 4px 10px; font-weight: 700; font-size: 11px;"
        )
        header_row.addWidget(ver_badge)
        root.addWidget(header)

        # 1. Configuración de carpetas y parámetros
        cfg_group = QGroupBox("Configuración de procesamiento y sonido")
        cfg_grid = QGridLayout(cfg_group)
        cfg_grid.setSpacing(7)

        cfg_grid.addWidget(QLabel("Carpeta de entrada:"), 0, 0)
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Selecciona la carpeta con la música original...")
        self.input_edit.editingFinished.connect(self._scan_input_folder)
        cfg_grid.addWidget(self.input_edit, 0, 1, 1, 4)
        self.btn_browse_in = QPushButton("Elegir carpeta...")
        self.btn_browse_in.clicked.connect(self._choose_input_dir)
        cfg_grid.addWidget(self.btn_browse_in, 0, 5)

        cfg_grid.addWidget(QLabel("Carpeta de salida:"), 1, 0)
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Selecciona dónde guardar los archivos procesados...")
        cfg_grid.addWidget(self.output_edit, 1, 1, 1, 4)
        self.btn_browse_out = QPushButton("Elegir carpeta...")
        self.btn_browse_out.clicked.connect(self._choose_output_dir)
        cfg_grid.addWidget(self.btn_browse_out, 1, 5)

        cfg_grid.addWidget(QLabel("Preset DSP:"), 2, 0)
        self.preset_combo = QComboBox()
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        cfg_grid.addWidget(self.preset_combo, 2, 1)

        self.btn_import_sts = QPushButton("Importar .sts...")
        self.btn_import_sts.setToolTip("Traduce un preset de Stereo Tool (.sts) a presets.json")
        self.btn_import_sts.clicked.connect(self._import_sts_preset)
        cfg_grid.addWidget(self.btn_import_sts, 2, 2)

        self.btn_edit_json = QPushButton("Abrir JSON")
        self.btn_edit_json.setToolTip("Abre presets.json en tu editor de texto")
        self.btn_edit_json.clicked.connect(self._open_presets_json)
        cfg_grid.addWidget(self.btn_edit_json, 2, 3)

        self.btn_reload_presets = QPushButton("Recargar")
        self.btn_reload_presets.clicked.connect(self._reload_presets)
        cfg_grid.addWidget(self.btn_reload_presets, 2, 4)

        format_row = QHBoxLayout()
        format_row.addWidget(QLabel("Formato:"))
        self.format_combo = QComboBox()
        for label, value in _OUTPUT_FORMATS:
            self.format_combo.addItem(label, value)
        format_row.addWidget(self.format_combo)
        cfg_grid.addLayout(format_row, 2, 5)

        self.preset_desc_label = QLabel("")
        self.preset_desc_label.setStyleSheet("color: #94a3b8; font-size: 12px;")
        cfg_grid.addWidget(self.preset_desc_label, 3, 1, 1, 5)

        # Tira visual de la cadena DSP activa
        chain_row = QHBoxLayout()
        chain_row.setSpacing(5)
        chain_stages = [
            ("declipper", "Declipper"),
            ("hpf", "HPF 30Hz"),
            ("agc", "AGC"),
            ("eq", "EQ 6B"),
            ("multiband", "Multibanda 5B"),
            ("deesser", "De-Esser"),
            ("stereo", "Estéreo"),
            ("clipper", "Soft Clip"),
            ("limiter", "True Peak"),
        ]
        for key, label in chain_stages:
            pill = QLabel(label)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._chain_pills[key] = pill
            chain_row.addWidget(pill)
        chain_row.addStretch(1)
        cfg_grid.addLayout(chain_row, 4, 1, 1, 5)

        # Controles visuales de ajuste rápido sobre el preset
        tune_row = QHBoxLayout()
        tune_row.setSpacing(10)

        tune_row.addWidget(QLabel("Volumen (LUFS):"))
        self.lufs_spin = QDoubleSpinBox()
        self.lufs_spin.setRange(-18.0, -10.0)
        self.lufs_spin.setSingleStep(0.5)
        self.lufs_spin.setDecimals(1)
        self.lufs_spin.valueChanged.connect(self._on_tuning_changed)
        tune_row.addWidget(self.lufs_spin)

        tune_row.addWidget(QLabel("Graves:"))
        self.bass_slider = QSlider(Qt.Orientation.Horizontal)
        self.bass_slider.setRange(-8, 8)
        self.bass_slider.setFixedWidth(85)
        self.bass_slider.valueChanged.connect(self._on_tuning_changed)
        tune_row.addWidget(self.bass_slider)
        self.bass_val_lbl = QLabel("+0.0 dB")
        self.bass_val_lbl.setMinimumWidth(52)
        tune_row.addWidget(self.bass_val_lbl)

        tune_row.addWidget(QLabel("Brillo:"))
        self.treble_slider = QSlider(Qt.Orientation.Horizontal)
        self.treble_slider.setRange(-8, 8)
        self.treble_slider.setFixedWidth(85)
        self.treble_slider.valueChanged.connect(self._on_tuning_changed)
        tune_row.addWidget(self.treble_slider)
        self.treble_val_lbl = QLabel("+0.0 dB")
        self.treble_val_lbl.setMinimumWidth(52)
        tune_row.addWidget(self.treble_val_lbl)

        tune_row.addWidget(QLabel("Estéreo:"))
        self.stereo_slider = QSlider(Qt.Orientation.Horizontal)
        self.stereo_slider.setRange(80, 135)
        self.stereo_slider.setFixedWidth(85)
        self.stereo_slider.valueChanged.connect(self._on_tuning_changed)
        tune_row.addWidget(self.stereo_slider)
        self.stereo_val_lbl = QLabel("100%")
        self.stereo_val_lbl.setMinimumWidth(40)
        tune_row.addWidget(self.stereo_val_lbl)

        self.chk_clipper = QCheckBox("Soft Clip")
        self.chk_clipper.toggled.connect(self._on_tuning_changed)
        tune_row.addWidget(self.chk_clipper)

        self.btn_reset_tune = QPushButton("Restablecer")
        self.btn_reset_tune.clicked.connect(self._reset_tuning_to_preset)
        tune_row.addWidget(self.btn_reset_tune)

        self.btn_save_preset = QPushButton("Guardar preset...")
        self.btn_save_preset.clicked.connect(self._save_custom_preset)
        tune_row.addWidget(self.btn_save_preset)

        cfg_grid.addLayout(tune_row, 5, 0, 1, 6)

        opts_row = QHBoxLayout()
        self.chk_suffix = QCheckBox(f"Agregar sufijo {DEFAULT_SUFFIX}")
        self.chk_recursive = QCheckBox("Incluir subcarpetas")
        self.chk_recursive.toggled.connect(self._scan_input_folder)
        opts_row.addWidget(self.chk_suffix)
        opts_row.addWidget(self.chk_recursive)
        opts_row.addStretch(1)
        opts_row.addWidget(QLabel("Hilos en paralelo:"))
        self.workers_spin = QSpinBox()
        cpu_count = os.cpu_count() or 2
        self.workers_spin.setRange(1, MAX_PARALLEL_WORKERS)
        self.workers_spin.setValue(max(1, min(cpu_count, MAX_PARALLEL_WORKERS)))
        self.workers_spin.setToolTip(
            f"Máximo {MAX_PARALLEL_WORKERS} archivos simultáneos para proteger la memoria RAM"
        )
        opts_row.addWidget(self.workers_spin)
        cfg_grid.addLayout(opts_row, 6, 0, 1, 6)

        root.addWidget(cfg_group)

        # 2. Barra de selección de canciones y botones de acción
        action_row = QHBoxLayout()
        self.btn_process = QPushButton("Procesar seleccionadas (0)")
        self.btn_process.setMinimumHeight(36)
        self.btn_process.setStyleSheet(
            "QPushButton { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
            "stop:0 #0284c7, stop:1 #2563eb); border-color: #38bdf8; color: white; "
            "font-weight: 700; padding: 6px 20px; border-radius: 7px; }"
            "QPushButton:hover:enabled { background: #0ea5e9; }"
            "QPushButton:disabled { background: #111827; color: #475569; border-color: #1e293b; }"
        )
        self.btn_process.clicked.connect(self._start_processing)

        self.btn_process_one = QPushButton("Procesar solo esta (1 a 1)")
        self.btn_process_one.setMinimumHeight(36)
        self.btn_process_one.setEnabled(False)
        self.btn_process_one.setToolTip("Procesa únicamente la canción seleccionada en la tabla")
        self.btn_process_one.setStyleSheet(
            "QPushButton:enabled { background-color: #065f46; border-color: #10b981; color: #ecfdf5; font-weight: 600; }"
            "QPushButton:hover:enabled { background-color: #059669; }"
        )
        self.btn_process_one.clicked.connect(self._start_single_processing)

        self.btn_cancel = QPushButton("Detener")
        self.btn_cancel.setMinimumHeight(36)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_processing)

        self.btn_add_files = QPushButton("+ Agregar archivos...")
        self.btn_add_files.setToolTip("Agrega canciones específicas sin procesar toda la carpeta")
        self.btn_add_files.clicked.connect(self._add_individual_files)

        self.btn_sel_all = QPushButton("Todas")
        self.btn_sel_all.clicked.connect(lambda: self._set_all_checked(True))
        self.btn_sel_none = QPushButton("Ninguna")
        self.btn_sel_none.clicked.connect(lambda: self._set_all_checked(False))
        self.btn_sel_inv = QPushButton("Invertir")
        self.btn_sel_inv.clicked.connect(self._invert_checked)

        self.btn_open_out = QPushButton("Abrir salida")
        self.btn_open_out.setEnabled(False)
        self.btn_open_out.clicked.connect(self._open_output_folder)

        self.btn_open_csv = QPushButton("Abrir CSV")
        self.btn_open_csv.setEnabled(False)
        self.btn_open_csv.clicked.connect(self._open_csv_report)

        action_row.addWidget(self.btn_process)
        action_row.addWidget(self.btn_process_one)
        action_row.addWidget(self.btn_cancel)
        action_row.addWidget(self.btn_add_files)
        action_row.addWidget(self.btn_sel_all)
        action_row.addWidget(self.btn_sel_none)
        action_row.addWidget(self.btn_sel_inv)
        action_row.addStretch(1)
        action_row.addWidget(self.btn_open_out)
        action_row.addWidget(self.btn_open_csv)
        root.addLayout(action_row)

        # Barras de progreso compactas
        prog_row = QHBoxLayout()
        prog_row.setSpacing(10)
        prog_row.addWidget(QLabel("Archivo:"))
        self.file_progress_bar = QProgressBar()
        self.file_progress_bar.setRange(0, 100)
        self.file_progress_bar.setValue(0)
        prog_row.addWidget(self.file_progress_bar, stretch=1)
        self.file_progress_label = QLabel("En espera")
        self.file_progress_label.setMinimumWidth(190)
        prog_row.addWidget(self.file_progress_label)

        prog_row.addWidget(QLabel("Total:"))
        self.total_progress_bar = QProgressBar()
        self.total_progress_bar.setRange(0, 100)
        self.total_progress_bar.setValue(0)
        prog_row.addWidget(self.total_progress_bar, stretch=1)
        self.total_progress_label = QLabel("0 / 0")
        self.total_progress_label.setMinimumWidth(85)
        prog_row.addWidget(self.total_progress_label)
        root.addLayout(prog_row)

        # 3. Lista de archivos con casilla de selección por canción
        self.table = QTableWidget(0, 7)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels(
            [
                "Archivo (marca los que deseas procesar)",
                "Estado",
                "Canales",
                "LUFS antes",
                "LUFS después",
                "Pico (dBTP)",
                "Aviso / Error",
            ]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header_view.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self.table.itemChanged.connect(self._on_table_item_changed)
        root.addWidget(self.table, stretch=1)

        # 4. Comparador visual de onda + Analizador de espectro acústico por canción
        ab_group = QGroupBox("Estudio visual por canción: Forma de Onda A/B y Analizador de Espectro Acústico")
        ab_layout = QVBoxLayout(ab_group)

        visual_split = QSplitter(Qt.Orientation.Horizontal)
        self.waveform_widget = WaveformCompareWidget()
        self.waveform_widget.seek_requested.connect(self._seek_preview_fraction)
        self.spectrum_widget = SpectrumAnalyzerWidget()
        visual_split.addWidget(self.waveform_widget)
        visual_split.addWidget(self.spectrum_widget)
        visual_split.setSizes([520, 520])
        ab_layout.addWidget(visual_split)

        ab_btns = QHBoxLayout()
        self.btn_analyze_song = QPushButton("Analizar espectro y onda")
        self.btn_analyze_song.setEnabled(False)
        self.btn_analyze_song.setStyleSheet(
            "QPushButton:enabled { border-color: #8b5cf6; color: #c4b5fd; }"
        )
        self.btn_analyze_song.clicked.connect(lambda: self._play_ab("analyze"))

        self.btn_listen_before = QPushButton("▶ Escuchar Antes (Original)")
        self.btn_listen_before.setEnabled(False)
        self.btn_listen_before.setStyleSheet(
            "QPushButton:enabled { border-color: #d97706; color: #fbbf24; }"
        )
        self.btn_listen_before.clicked.connect(lambda: self._play_ab("before"))

        self.btn_listen_after = QPushButton("▶ Escuchar Después (Procesado)")
        self.btn_listen_after.setEnabled(False)
        self.btn_listen_after.setStyleSheet(
            "QPushButton:enabled { border-color: #0891b2; color: #22d3ee; }"
        )
        self.btn_listen_after.clicked.connect(lambda: self._play_ab("after"))

        self.btn_stop_preview = QPushButton("⏹ Detener")
        self.btn_stop_preview.setEnabled(False)
        self.btn_stop_preview.clicked.connect(self._stop_preview)

        self.preview_progress = QProgressBar()
        self.preview_progress.setRange(0, 15000)
        self.preview_progress.setValue(0)
        self.preview_progress.setTextVisible(False)

        ab_btns.addWidget(self.btn_analyze_song)
        ab_btns.addWidget(self.btn_listen_before)
        ab_btns.addWidget(self.btn_listen_after)
        ab_btns.addWidget(self.btn_stop_preview)
        ab_btns.addWidget(self.preview_progress, stretch=1)
        ab_layout.addLayout(ab_btns)

        self.preview_status_label = QLabel(
            "Selecciona una canción arriba para ver su espectro acústico (25 Hz – 18 kHz) y comparar Antes vs. Después."
        )
        self.preview_status_label.setStyleSheet("color: #94a3b8; font-size: 12px;")
        ab_layout.addWidget(self.preview_status_label)

        root.addWidget(ab_group)

        self.statusBar().showMessage("Listo.")

    def _update_chain_pills(self, preset: Preset) -> None:
        active_map = {
            "declipper": preset.declipper.enabled,
            "hpf": preset.highpass_hz > 0,
            "agc": True,
            "eq": True,
            "multiband": True,
            "deesser": preset.deesser.max_reduction_db > 0,
            "stereo": preset.stereo_widener.enabled and abs(preset.stereo_widener.width - 1.0) > 1e-3,
            "clipper": preset.soft_clipper.enabled and preset.soft_clipper.drive_db > 0,
            "limiter": True,
        }
        for key, pill in self._chain_pills.items():
            is_on = active_map.get(key, True)
            if is_on:
                pill.setStyleSheet(
                    "background-color: #064e3b; color: #34d399; border: 1px solid #059669; "
                    "border-radius: 10px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
                )
            else:
                pill.setStyleSheet(
                    "background-color: #0b1220; color: #475569; border: 1px solid #1e293b; "
                    "border-radius: 10px; padding: 2px 8px; font-size: 11px;"
                )

    def _check_ffmpeg_banner(self) -> None:
        try:
            bins = find_ffmpeg_binaries()
            self.statusBar().showMessage(f"Motor DSP listo | FFmpeg: {bins.ffmpeg}")
        except Exception as exc:
            QMessageBox.warning(
                self,
                "FFmpeg no encontrado",
                f"No se pudo detectar un binario válido de FFmpeg:\n{exc}",
            )

    def _reload_presets(self) -> None:
        try:
            default_name, presets = load_presets(self._presets_path)
        except Exception as exc:
            QMessageBox.critical(self, "Error en presets.json", str(exc))
            return

        current = self.preset_combo.currentText()
        self._default_preset_name = default_name
        self._presets = presets
        self._preview_cache.clear()

        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for name in presets:
            self.preset_combo.addItem(name)
        target = current if current in presets else default_name
        self.preset_combo.setCurrentText(target)
        self.preset_combo.blockSignals(False)
        self._on_preset_changed(target)

    def _import_sts_preset(self) -> None:
        sts_file, _ = QFileDialog.getOpenFileName(
            self,
            "Importar preset de Stereo Tool (.sts)",
            "",
            "Presets Stereo Tool (*.sts);;Todos los archivos (*)",
        )
        if not sts_file:
            return

        sts_path = Path(sts_file)
        name, ok = QInputDialog.getText(
            self,
            "Nombre del preset",
            "Nombre con el que se guardará en presets.json:",
            text=sts_path.stem,
        )
        if not ok or not name.strip():
            return

        try:
            result = import_sts_file(
                sts_path=sts_path,
                preset_name=name.strip(),
                presets_path=self._presets_path,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Error al importar .sts", str(exc))
            return

        self._reload_presets()
        self.preset_combo.setCurrentText(result.preset_name)

        translated_txt = "\n".join(f"  • {item}" for item in result.translated_items)
        ignored_txt = (
            "\n\nSecciones exclusivas de Stereo Tool ignoradas:\n"
            + "\n".join(f"  • {item}" for item in result.ignored_items)
            if result.ignored_items
            else ""
        )
        QMessageBox.information(
            self,
            "Preset importado",
            f"Se importó '{result.preset_name}' en presets.json.\n\n"
            f"Parámetros traducidos:\n{translated_txt}{ignored_txt}",
        )

    def _on_preset_changed(self, name: str) -> None:
        preset = self._presets.get(name)
        if not preset:
            self.preset_desc_label.setText("")
            return
        self._sync_tuning_controls_from_preset(preset)
        effective = self._effective_preset()
        if effective:
            self.preset_desc_label.setText(
                f"Objetivo: {effective.target_lufs:.1f} LUFS | Techo: {effective.true_peak_dbtp:.1f} dBTP — {preset.description}"
            )
            self._update_chain_pills(effective)

    def _sync_tuning_controls_from_preset(self, preset: Preset) -> None:
        widgets = (
            self.lufs_spin,
            self.bass_slider,
            self.treble_slider,
            self.stereo_slider,
            self.chk_clipper,
        )
        for w in widgets:
            w.blockSignals(True)
        self.lufs_spin.setValue(preset.target_lufs)
        self.bass_slider.setValue(0)
        self.treble_slider.setValue(0)
        width_pct = (
            int(round(preset.stereo_widener.width * 100))
            if preset.stereo_widener.enabled
            else 100
        )
        self.stereo_slider.setValue(max(80, min(135, width_pct)))
        self.chk_clipper.setChecked(preset.soft_clipper.enabled)
        for w in widgets:
            w.blockSignals(False)
        self._refresh_tuning_labels()

    def _refresh_tuning_labels(self) -> None:
        bass_db = self.bass_slider.value() * 0.5
        treble_db = self.treble_slider.value() * 0.5
        self.bass_val_lbl.setText(f"{bass_db:+.1f} dB")
        self.treble_val_lbl.setText(f"{treble_db:+.1f} dB")
        self.stereo_val_lbl.setText(f"{self.stereo_slider.value()}%")

    def _on_tuning_changed(self) -> None:
        self._refresh_tuning_labels()
        effective = self._effective_preset()
        if effective:
            self._update_chain_pills(effective)
            base = self._presets.get(self.preset_combo.currentText())
            desc = base.description if base else ""
            self.preset_desc_label.setText(
                f"Objetivo: {effective.target_lufs:.1f} LUFS | Techo: {effective.true_peak_dbtp:.1f} dBTP — {desc}"
            )

    def _reset_tuning_to_preset(self) -> None:
        preset = self._presets.get(self.preset_combo.currentText())
        if preset:
            self._sync_tuning_controls_from_preset(preset)
            self._on_tuning_changed()

    def _effective_preset(self) -> Preset | None:
        base = self._presets.get(self.preset_combo.currentText())
        if base is None:
            return None
        return build_tuned_preset(
            base,
            target_lufs=self.lufs_spin.value(),
            bass_trim_db=self.bass_slider.value() * 0.5,
            treble_trim_db=self.treble_slider.value() * 0.5,
            stereo_width=self.stereo_slider.value() / 100.0,
            soft_clipper_enabled=self.chk_clipper.isChecked(),
        )

    def _tuning_signature(self) -> str:
        return (
            f"{self.preset_combo.currentText()}|"
            f"{self.lufs_spin.value():.1f}|"
            f"{self.bass_slider.value()}|"
            f"{self.treble_slider.value()}|"
            f"{self.stereo_slider.value()}|"
            f"{int(self.chk_clipper.isChecked())}"
        )

    def _open_presets_json(self) -> None:
        try:
            path = ensure_editable_presets_file(self._presets_path)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        except Exception as exc:
            QMessageBox.warning(self, "Error al abrir presets.json", str(exc))

    def _save_custom_preset(self) -> None:
        effective = self._effective_preset()
        if effective is None:
            return
        name, ok = QInputDialog.getText(
            self,
            "Guardar preset personalizado",
            "Nombre del nuevo preset:",
            text=f"{effective.name} Custom",
        )
        if not ok or not name.strip():
            return
        clean_name = name.strip()
        try:
            saved_path = save_custom_preset(clean_name, effective, presets_path=self._presets_path)
        except Exception as exc:
            QMessageBox.critical(self, "Error al guardar preset", str(exc))
            return
        self._reload_presets()
        self.preset_combo.setCurrentText(clean_name)
        QMessageBox.information(
            self,
            "Preset guardado",
            f"Preset '{clean_name}' guardado en:\n{saved_path}",
        )

    def _choose_input_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta de entrada")
        if folder:
            self.input_edit.setText(folder)
            self._scan_input_folder()

    def _choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta de salida")
        if folder:
            self.output_edit.setText(folder)

    def _populate_table_from_files(self, base_dir: Path | None) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._files))
        for row, path in enumerate(self._files):
            if base_dir is not None:
                try:
                    label = str(path.relative_to(base_dir))
                except ValueError:
                    label = path.name
            else:
                label = path.name
            item = QTableWidgetItem(label)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.table.setItem(row, 0, item)
            self._set_row_status(row, "pendiente")
            for col in range(2, 7):
                self.table.setItem(row, col, QTableWidgetItem(""))
        self.table.blockSignals(False)
        self._update_selected_count()

    def _scan_input_folder(self) -> None:
        raw = self.input_edit.text().strip()
        if not raw:
            return
        in_dir = Path(raw)
        if not in_dir.is_dir():
            return

        files = discover_audio_files(in_dir, recursive=self.chk_recursive.isChecked())
        if len(files) > MAX_BATCH_FILES:
            QMessageBox.warning(
                self,
                "Límite de lote alcanzado",
                f"Se encontraron {len(files)} archivos, pero el límite seguro por lote es "
                f"{MAX_BATCH_FILES} para evitar saturar la memoria.\n"
                f"Se cargarán solo los primeros {MAX_BATCH_FILES} archivos.",
            )
            files = files[:MAX_BATCH_FILES]
        self._files = files
        self._populate_table_from_files(in_dir)

        self.file_progress_bar.setValue(0)
        self.file_progress_label.setText("En espera")
        self.total_progress_bar.setValue(0)
        self.total_progress_label.setText(f"0 / {len(files)}")
        self.statusBar().showMessage(f"{len(files)} archivos de audio encontrados en {in_dir.name}.")
        self._on_table_selection_changed()

    def _add_individual_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_INPUT_EXTENSIONS))
        chosen, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleccionar uno o varios archivos de audio",
            self.input_edit.text().strip() or "",
            f"Archivos de audio ({exts});;Todos (*)",
        )
        if not chosen:
            return

        paths = [Path(p) for p in chosen]
        if not self.input_edit.text().strip():
            self.input_edit.setText(str(paths[0].parent))

        existing = set(self._files)
        merged = list(self._files)
        for p in paths:
            if p not in existing:
                merged.append(p)
                existing.add(p)

        self._files = merged[:MAX_BATCH_FILES]
        in_raw = self.input_edit.text().strip()
        base = Path(in_raw) if in_raw and Path(in_raw).is_dir() else None
        self._populate_table_from_files(base)
        self.statusBar().showMessage(f"{len(self._files)} archivos en lista.")
        self._on_table_selection_changed()

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None:
                item.setCheckState(state)
        self.table.blockSignals(False)
        self._update_selected_count()

    def _invert_checked(self) -> None:
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None:
                new_state = (
                    Qt.CheckState.Unchecked
                    if item.checkState() == Qt.CheckState.Checked
                    else Qt.CheckState.Checked
                )
                item.setCheckState(new_state)
        self.table.blockSignals(False)
        self._update_selected_count()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._update_selected_count()

    def _selected_rows_for_processing(self) -> list[tuple[int, Path]]:
        selected: list[tuple[int, Path]] = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked and row < len(self._files):
                selected.append((row, self._files[row]))
        return selected

    def _update_selected_count(self) -> None:
        count = len(self._selected_rows_for_processing())
        self.btn_process.setText(f"Procesar seleccionadas ({count})")
        self.sel_count_badge.setText(f"{count} seleccionadas")

    def _set_row_status(self, row: int, status: str) -> None:
        item = QTableWidgetItem(status)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        fg, bg = _STATUS_COLORS.get(status, ("#f8fafc", "#1e293b"))
        item.setForeground(QColor(fg))
        item.setBackground(QColor(bg))
        self.table.setItem(row, 1, item)

    def _set_controls_running(self, running: bool) -> None:
        self.btn_process.setEnabled(not running)
        self.btn_process_one.setEnabled(not running and self._selected_audio_path() is not None)
        self.btn_cancel.setEnabled(running)
        self.btn_add_files.setEnabled(not running)
        self.btn_sel_all.setEnabled(not running)
        self.btn_sel_none.setEnabled(not running)
        self.btn_sel_inv.setEnabled(not running)
        self.btn_browse_in.setEnabled(not running)
        self.btn_browse_out.setEnabled(not running)
        self.input_edit.setEnabled(not running)
        self.output_edit.setEnabled(not running)
        self.preset_combo.setEnabled(not running)
        self.btn_import_sts.setEnabled(not running)
        self.btn_edit_json.setEnabled(not running)
        self.btn_reload_presets.setEnabled(not running)
        self.lufs_spin.setEnabled(not running)
        self.bass_slider.setEnabled(not running)
        self.treble_slider.setEnabled(not running)
        self.stereo_slider.setEnabled(not running)
        self.chk_clipper.setEnabled(not running)
        self.btn_reset_tune.setEnabled(not running)
        self.btn_save_preset.setEnabled(not running)
        self.format_combo.setEnabled(not running)
        self.chk_suffix.setEnabled(not running)
        self.chk_recursive.setEnabled(not running)
        self.workers_spin.setEnabled(not running)

    def _start_processing(self) -> None:
        if not self._files and self.input_edit.text().strip():
            self._scan_input_folder()

        selected_pairs = self._selected_rows_for_processing()
        if not selected_pairs:
            QMessageBox.information(
                self,
                "Sin canciones seleccionadas",
                "Marca al menos una canción en la lista (o agrega archivos individuales) para procesarla.",
            )
            return
        self._launch_processing_pairs(selected_pairs)

    def _start_single_processing(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            QMessageBox.information(
                self,
                "Ninguna canción elegida",
                "Haz clic sobre una canción en la tabla para procesarla individualmente.",
            )
            return
        row = rows[0].row()
        if not (0 <= row < len(self._files)):
            return
        self._launch_processing_pairs([(row, self._files[row])])

    def _launch_processing_pairs(self, selected_pairs: list[tuple[int, Path]]) -> None:
        out_raw = self.output_edit.text().strip()
        if not out_raw:
            QMessageBox.warning(
                self, "Falta carpeta de salida", "Debes seleccionar la carpeta de salida."
            )
            return

        selected_files = [p for _row, p in selected_pairs]
        in_raw = self.input_edit.text().strip()
        in_dir = Path(in_raw) if in_raw and Path(in_raw).is_dir() else selected_files[0].parent
        out_dir = Path(out_raw)

        if in_dir.resolve() == out_dir.resolve():
            QMessageBox.warning(
                self,
                "Carpeta inválida",
                "La carpeta de salida no puede ser la misma que la de entrada.",
            )
            return

        preset = self._effective_preset()
        if not preset:
            QMessageBox.warning(self, "Preset inválido", "Selecciona un preset válido.")
            return

        row_lookup = {p.resolve(): row for row, p in selected_pairs}
        for row, p in selected_pairs:
            row_lookup[p] = row

        options = ProcessingOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            preset=preset,
            output_format=str(self.format_combo.currentData()),
            add_suffix=self.chk_suffix.isChecked(),
            recursive=self.chk_recursive.isChecked(),
            workers=int(self.workers_spin.value()),
            engine="dsp",
        )

        self._last_report_path = None
        self._active_batch_total = len(selected_files)
        self.btn_open_out.setEnabled(False)
        self.btn_open_csv.setEnabled(False)
        self.total_progress_bar.setRange(0, self._active_batch_total)
        self.total_progress_bar.setValue(0)
        self.total_progress_label.setText(f"0 / {self._active_batch_total}")
        self._set_controls_running(True)

        self._batch_thread = QThread(self)
        self._batch_worker = BatchWorker(options, selected_files, row_lookup)
        self._batch_worker.moveToThread(self._batch_thread)
        self._batch_thread.started.connect(self._batch_worker.run)
        self._batch_worker.file_started.connect(self._on_file_started)
        self._batch_worker.file_stage.connect(self._on_file_stage)
        self._batch_worker.file_finished.connect(self._on_file_finished)
        self._batch_worker.batch_finished.connect(self._on_batch_finished)
        self._batch_worker.batch_failed.connect(self._on_batch_failed)
        self._batch_thread.start()

    def _cancel_processing(self) -> None:
        if self._batch_worker:
            self._batch_worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.statusBar().showMessage("Deteniendo después de los archivos en curso...")

    def _on_file_started(self, row: int, filename: str) -> None:
        if 0 <= row < self.table.rowCount():
            self._set_row_status(row, "procesando")
        self.file_progress_bar.setValue(5)
        self.file_progress_label.setText(f"{filename} — Iniciando")

    def _on_file_stage(self, row: int, filename: str, pct: int, stage: str) -> None:
        self.file_progress_bar.setValue(pct)
        self.file_progress_label.setText(f"{filename} — {stage}")

    def _on_file_finished(self, row: int, done_count: int, res: FileResult) -> None:
        if 0 <= row < self.table.rowCount():
            self._set_row_status(row, res.status)
            ch_txt = "mono" if res.is_mono else ("estéreo" if res.channels >= 2 else "")
            lufs_b = f"{res.lufs_before:.2f}" if res.lufs_before is not None else ""
            lufs_a = f"{res.lufs_after:.2f}" if res.lufs_after is not None else ""
            tp_a = (
                f"{res.true_peak_after_dbtp:.2f}"
                if res.true_peak_after_dbtp is not None
                else ""
            )
            self.table.setItem(row, 2, QTableWidgetItem(ch_txt))
            self.table.setItem(row, 3, QTableWidgetItem(lufs_b))
            self.table.setItem(row, 4, QTableWidgetItem(lufs_a))
            self.table.setItem(row, 5, QTableWidgetItem(tp_a))
            self.table.setItem(row, 6, QTableWidgetItem(res.message))

        self.total_progress_bar.setValue(done_count)
        self.total_progress_label.setText(f"{done_count} / {self._active_batch_total}")

    def _cleanup_batch_thread(self) -> None:
        if self._batch_thread:
            self._batch_thread.quit()
            self._batch_thread.wait(3000)
            self._batch_thread.deleteLater()
            self._batch_thread = None
        if self._batch_worker:
            self._batch_worker.deleteLater()
            self._batch_worker = None

    def _on_batch_finished(self, results: list[FileResult], report_path_str: str) -> None:
        self._cleanup_batch_thread()
        self._set_controls_running(False)
        self._last_report_path = Path(report_path_str)
        self.btn_open_out.setEnabled(True)
        self.btn_open_csv.setEnabled(self._last_report_path.is_file())
        self.file_progress_bar.setValue(100)
        self.file_progress_label.setText("Completado")

        ok_n = sum(1 for r in results if r.status == "listo")
        skip_n = sum(1 for r in results if r.status == "saltado")
        err_n = sum(1 for r in results if r.status == "error")
        summary = f"Terminado: {ok_n} listos, {skip_n} saltados, {err_n} con error."
        self.statusBar().showMessage(summary)
        QMessageBox.information(
            self,
            "Proceso terminado",
            f"{summary}\n\nReporte guardado en:\n{report_path_str}",
        )

    def _on_batch_failed(self, err_msg: str) -> None:
        self._cleanup_batch_thread()
        self._set_controls_running(False)
        self.statusBar().showMessage(f"Error: {err_msg}")
        QMessageBox.critical(self, "Error al procesar", err_msg)

    def _open_output_folder(self) -> None:
        out_raw = self.output_edit.text().strip()
        if out_raw and Path(out_raw).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(out_raw))

    def _open_csv_report(self) -> None:
        if self._last_report_path and self._last_report_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_report_path)))

    # -----------------------------------------------------------------------
    # Comparador visual de onda + Espectro acústico por canción
    # -----------------------------------------------------------------------
    def _selected_audio_path(self) -> Path | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._files):
            return self._files[idx]
        return None

    def _on_table_selection_changed(self) -> None:
        path = self._selected_audio_path()
        has_sel = path is not None
        self.btn_process_one.setEnabled(has_sel and self._batch_thread is None)
        self.btn_analyze_song.setEnabled(has_sel)
        self.btn_listen_before.setEnabled(has_sel)
        self.btn_listen_after.setEnabled(has_sel)
        if path is not None:
            sig = self._tuning_signature()
            cached = self._preview_cache.get((str(path), sig))
            if cached:
                self.waveform_widget.set_waveforms(cached.before_peaks, cached.after_peaks)
                self.spectrum_widget.set_spectra(cached.before_spectrum, cached.after_spectrum)
            else:
                self.waveform_widget.clear()
                self.spectrum_widget.clear()

    def _play_ab(self, action: str) -> None:
        path = self._selected_audio_path()
        if path is None:
            return
        preset = self._effective_preset()
        if preset is None:
            return

        cache_key = (str(path), self._tuning_signature())
        cached = self._preview_cache.get(cache_key)
        if cached is not None:
            if action == "analyze":
                self._show_analysis(cached)
            else:
                self._start_playback(cached, action)
            return

        if self._preview_thread is not None:
            return

        self._pending_preview_action = action
        self.btn_analyze_song.setEnabled(False)
        self.btn_listen_before.setEnabled(False)
        self.btn_listen_after.setEnabled(False)
        self.preview_status_label.setText(
            f"Analizando espectro y preparando comparación de 15 s para {path.name}..."
        )

        sub_dir = Path(self._preview_tmp.name) / f"item_{abs(hash(cache_key))}"
        self._preview_thread = QThread(self)
        self._preview_worker = PreviewWorker(path, preset, sub_dir)
        self._preview_worker.moveToThread(self._preview_thread)
        self._preview_thread.started.connect(self._preview_worker.run)
        self._preview_worker.ready.connect(self._on_preview_ready)
        self._preview_worker.failed.connect(self._on_preview_failed)
        self._preview_thread.start()

    def _cleanup_preview_thread(self) -> None:
        if self._preview_thread:
            self._preview_thread.quit()
            self._preview_thread.wait(3000)
            self._preview_thread.deleteLater()
            self._preview_thread = None
        if self._preview_worker:
            self._preview_worker.deleteLater()
            self._preview_worker = None

    def _on_preview_ready(self, path_str: str, pair: PreviewPair) -> None:
        self._cleanup_preview_thread()
        sig = self._tuning_signature()
        if len(self._preview_cache) >= MAX_PREVIEW_CACHE:
            oldest_key = next(iter(self._preview_cache))
            self._preview_cache.pop(oldest_key, None)
        self._preview_cache[(path_str, sig)] = pair
        self._on_table_selection_changed()
        action = self._pending_preview_action or "after"
        self._pending_preview_action = None
        if action == "analyze":
            self._show_analysis(pair)
        else:
            self._start_playback(pair, action)

    def _on_preview_failed(self, err_msg: str) -> None:
        self._cleanup_preview_thread()
        self._on_table_selection_changed()
        self.preview_status_label.setText(f"No se pudo analizar la canción: {err_msg}")

    def _show_analysis(self, pair: PreviewPair) -> None:
        self.waveform_widget.set_waveforms(pair.before_peaks, pair.after_peaks, active_side="after")
        self.spectrum_widget.set_spectra(pair.before_spectrum, pair.after_spectrum)
        start_m, start_s = divmod(int(pair.start_s), 60)
        end_m, end_s = divmod(int(pair.start_s + pair.duration_s), 60)
        self.preview_status_label.setText(
            f"Análisis listo [{start_m}:{start_s:02d}–{end_m}:{end_s:02d}] — "
            f"Original: {pair.original_lufs:.1f} LUFS → Procesado: {pair.processed_lufs:.1f} LUFS "
            f"(comparación igualada a {pair.matched_lufs:.1f} LUFS)"
        )

    def _start_playback(self, pair: PreviewPair, side: str) -> None:
        resume_pos = 0
        if (
            self._current_preview_pair == pair
            and self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        ):
            resume_pos = self._player.position()

        self._current_preview_pair = pair
        self.waveform_widget.set_waveforms(pair.before_peaks, pair.after_peaks, active_side=side)
        self.spectrum_widget.set_spectra(pair.before_spectrum, pair.after_spectrum)

        wav_path = pair.before_wav if side == "before" else pair.after_wav
        side_label = "ANTES (original)" if side == "before" else "DESPUÉS (procesado)"

        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(str(wav_path)))
        if resume_pos > 0:
            self._player.setPosition(resume_pos)
        self._player.play()
        self.btn_stop_preview.setEnabled(True)

        start_m, start_s = divmod(int(pair.start_s), 60)
        end_m, end_s = divmod(int(pair.start_s + pair.duration_s), 60)
        self.preview_status_label.setText(
            f"Reproduciendo {side_label} [{start_m}:{start_s:02d}–{end_m}:{end_s:02d}] — "
            f"Volumen igualado a {pair.matched_lufs:.1f} LUFS "
            f"(Original: {pair.original_lufs:.1f} LUFS → Procesado: {pair.processed_lufs:.1f} LUFS)"
        )

    def _seek_preview_fraction(self, fraction: float) -> None:
        dur = self._player.duration()
        if dur > 0:
            self._player.setPosition(int(fraction * dur))

    def _stop_preview(self) -> None:
        self._player.stop()
        self.btn_stop_preview.setEnabled(False)
        self.preview_progress.setValue(0)
        self.waveform_widget.set_progress(0.0)

    def _on_player_position(self, pos_ms: int) -> None:
        self.preview_progress.setValue(pos_ms)
        dur = self._player.duration()
        if dur > 0:
            self.waveform_widget.set_progress(pos_ms / float(dur))

    def _on_player_duration(self, dur_ms: int) -> None:
        if dur_ms > 0:
            self.preview_progress.setRange(0, dur_ms)

    def _on_player_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state == QMediaPlayer.PlaybackState.StoppedState:
            self.btn_stop_preview.setEnabled(False)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if not urls:
            return
        dropped_paths = [Path(u.toLocalFile()) for u in urls if u.isLocalFile()]
        audio_files: list[Path] = []
        for p in dropped_paths:
            if p.is_dir():
                self.input_edit.setText(str(p))
                audio_files.extend(discover_audio_files(p, recursive=self.chk_recursive.isChecked()))
            elif p.is_file() and p.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS:
                audio_files.append(p)

        if not audio_files:
            return

        if not self.input_edit.text().strip():
            self.input_edit.setText(str(audio_files[0].parent))

        existing = set(self._files)
        merged = list(self._files)
        for p in audio_files:
            if p not in existing:
                merged.append(p)
                existing.add(p)

        self._files = merged[:MAX_BATCH_FILES]
        in_raw = self.input_edit.text().strip()
        base = Path(in_raw) if in_raw and Path(in_raw).is_dir() else None
        self._populate_table_from_files(base)
        self.table.selectRow(len(self._files) - 1)
        self.statusBar().showMessage(f"{len(self._files)} archivos en lista.")
        event.acceptProposedAction()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._player.stop()
        if self._batch_worker:
            self._batch_worker.cancel()
        self._cleanup_batch_thread()
        self._cleanup_preview_thread()
        self._preview_tmp.cleanup()
        super().closeEvent(event)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = RadioProcessorWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
