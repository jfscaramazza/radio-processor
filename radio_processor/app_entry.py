"""Punto de entrada para el ejecutable empaquetado con PyInstaller."""

from __future__ import annotations

import multiprocessing

from radio_processor.gui import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
