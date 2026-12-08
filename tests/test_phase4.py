"""Pruebas automáticas de Fase 4: empaquetado PyInstaller y resolución de binarios congelados."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from radio_processor.config import get_default_presets_path
from radio_processor.ffmpeg_utils import find_ffmpeg_binaries


def test_build_files_exist() -> None:
    """Los archivos de empaquetado para macOS y Windows existen."""
    root = Path(__file__).resolve().parent.parent
    assert (root / "radio_processor.spec").is_file()
    assert (root / "radio_processor" / "app_entry.py").is_file()
    assert (root / "scripts" / "build_macos.sh").is_file()
    assert (root / "scripts" / "build_windows.ps1").is_file()


def test_frozen_resolution_finds_bundled_presets_and_ffmpeg(tmp_path: Path, monkeypatch) -> None:
    """En modo PyInstaller (sys.frozen=True), resuelve presets.json y bin/ffmpeg sin PATH."""
    bundle_dir = tmp_path / "bundle"
    bin_dir = bundle_dir / "bin"
    bin_dir.mkdir(parents=True)

    # Copiar presets.json y crear un ffmpeg/ffprobe simulado usando los reales
    real_bins = find_ffmpeg_binaries()
    (bundle_dir / "presets.json").write_text("{}", encoding="utf-8")
    exe_ffmpeg = bin_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    exe_ffprobe = bin_dir / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    exe_ffmpeg.symlink_to(real_bins.ffmpeg)
    exe_ffprobe.symlink_to(real_bins.ffprobe)

    fake_exe = tmp_path / "RadioProcessor"
    fake_exe.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    monkeypatch.setenv("PATH", "")
    find_ffmpeg_binaries.cache_clear()

    try:
        resolved_presets = get_default_presets_path()
        assert resolved_presets == bundle_dir / "presets.json"

        resolved_bins = find_ffmpeg_binaries()
        assert resolved_bins.ffmpeg == exe_ffmpeg
        assert resolved_bins.ffprobe == exe_ffprobe

        # Si el usuario coloca un presets.json editable junto al ejecutable, tiene prioridad
        user_presets = tmp_path / "presets.json"
        user_presets.write_text("{}", encoding="utf-8")
        assert get_default_presets_path() == user_presets
    finally:
        find_ffmpeg_binaries.cache_clear()


def test_packaged_macos_app_runs_bundled_ffmpeg_if_built() -> None:
    """Si dist/RadioProcessor.app fue compilada, su FFmpeg incluido funciona sin PATH."""
    if sys.platform != "darwin":
        return
    root = Path(__file__).resolve().parent.parent
    app_path = root / "dist" / "RadioProcessor.app"
    if not app_path.is_dir():
        return

    bundled_ffmpeg = app_path / "Contents" / "Frameworks" / "bin" / "ffmpeg"
    bundled_ffprobe = app_path / "Contents" / "Frameworks" / "bin" / "ffprobe"
    bundled_presets = app_path / "Contents" / "Frameworks" / "presets.json"

    assert bundled_ffmpeg.is_file()
    assert bundled_ffprobe.is_file()
    assert bundled_presets.is_file()

    proc = subprocess.run(
        [str(bundled_ffmpeg), "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        env={"PATH": ""},
        check=False,
    )
    assert proc.returncode == 0
    assert "loudnorm" in proc.stdout
