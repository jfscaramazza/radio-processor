# -*- mode: python ; coding: utf-8 -*-
"""Especificación de PyInstaller para macOS (.app) y Windows (.exe) con FFmpeg incluido."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from radio_processor.ffmpeg_utils import find_ffmpeg_binaries  # noqa: E402

ffmpeg_bins = find_ffmpeg_binaries()

binaries = [
    (str(ffmpeg_bins.ffmpeg), "bin"),
    (str(ffmpeg_bins.ffprobe), "bin"),
]

datas = [
    (str(PROJECT_ROOT / "presets.json"), "."),
    (str(PROJECT_ROOT / "assets"), "assets"),
]

hiddenimports = collect_submodules("radio_processor")

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "tkinter",
]

a = Analysis(
    [str(PROJECT_ROOT / "radio_processor" / "app_entry.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

if sys.platform == "darwin":
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="RadioProcessor",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="RadioProcessor",
    )
    app = BUNDLE(
        coll,
        name="RadioProcessor.app",
        icon=str(PROJECT_ROOT / "assets" / "icon.icns"),
        bundle_identifier="com.radioprocessor.app",
        info_plist={
            "CFBundleName": "Radio Processor",
            "CFBundleDisplayName": "Radio Processor",
            "CFBundleShortVersionString": "1.2.0",
            "NSHighResolutionCapable": True,
        },
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="RadioProcessor",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="RadioProcessor",
    )
