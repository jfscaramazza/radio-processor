# Radio Processor

Procesador de audio offline por lotes para radio por streaming (estilo Stereo Tool), escrito en Python con interfaz **PySide6**, motor DSP **NumPy/SciPy** y **FFmpeg**.

## Características

- **Cadena DSP completa:**
  1. Decodificación a PCM float32, 48 kHz (conserva mono con aviso).
  2. *Declipper* básico por spline cúbico.
  3. Filtro pasa-altos Butterworth 12 dB/oct a 30 Hz.
  4. AGC lento (-18 LUFS de corto plazo, rango ±6 / ±9 dB).
  5. Ecualizador estándar de 6 bandas + pasa-bajos opcional a 16 kHz.
  6. Compresor multibanda de 5 bandas con crossovers Linkwitz-Riley de 4.º orden.
  7. *De-esser* suave en 5–8 kHz.
  8. Expansor estéreo suave (graves centrados en mono).
  9. *Soft Clipper* x4 + Limitador de pico verdadero con *lookahead* de 5 ms y sobremuestreo x4.
  10. Normalización final en dos pasadas según ITU-R BS.1770-4 (`pyloudnorm`).
- **Presets editables** en `presets.json` (`Radio Streaming`, `Suave`, `Fuerte`) + importador de presets `.sts` de Stereo Tool.
- **Comparador visual A/B de 15 segundos** con forma de onda y volumen igualado en LUFS.
- **Metadatos, portadas y protección:** conserva etiquetas y carátulas, nunca modifica los originales, salta archivos ya procesados y genera `reporte_radio.csv`.

## Uso rápido en desarrollo

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m radio_processor.gui
```

## Pruebas automáticas

```bash
.venv/bin/pytest -v
```

## Empaquetado

- **macOS:** `./scripts/build_macos.sh` -> `dist/RadioProcessor.app`
- **Windows:** `.\scripts\build_windows.ps1` -> `dist\RadioProcessor\RadioProcessor.exe`
