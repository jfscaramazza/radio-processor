"""Pruebas automáticas de Fase 1: sonoridad, techo dBTP, saltos, metadatos y mono."""

from __future__ import annotations

import csv
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from mutagen.flac import FLAC
from mutagen.id3 import APIC, COMM, ID3, TALB, TIT2, TPE1
from mutagen.mp3 import MP3
from scipy.io import wavfile

from radio_processor import PROCESSED_TAG_MARKER, TARGET_SAMPLE_RATE
from radio_processor.batch import process_folder
from radio_processor.config import ProcessingOptions, get_preset
from radio_processor.ffmpeg_utils import find_ffmpeg_binaries, probe_audio
from radio_processor.metadata import extract_metadata
from radio_processor.metering import measure_file

# Imagen PNG mínima válida de 1x1 píxel para probar conservación de portada
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _generate_sine(
    duration_s: float = 6.0,
    freq_hz: float = 1000.0,
    target_lufs: float = -24.0,
    channels: int = 2,
    sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    t = np.arange(int(duration_s * sr), dtype=np.float64) / sr
    wave = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    audio = wave if channels == 1 else np.column_stack([wave, wave])
    meter = pyln.Meter(sr)
    current = meter.integrated_loudness(audio)
    gain = 10.0 ** ((target_lufs - current) / 20.0)
    return (audio * gain).astype(np.float32)


def _generate_pink_noise(
    duration_s: float = 8.0,
    target_lufs: float = -24.0,
    channels: int = 2,
    sr: int = TARGET_SAMPLE_RATE,
    seed: int = 42,
) -> np.ndarray:
    """Genera ruido rosa filtrado en frecuencia (-3 dB/oct) escalado a target_lufs."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    scale[0] = 0.0

    ch_list = []
    for _ in range(channels):
        white = rng.standard_normal(n)
        pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
        pink /= np.max(np.abs(pink)) + 1e-12
        ch_list.append(pink * 0.2)

    audio = ch_list[0] if channels == 1 else np.column_stack(ch_list)
    meter = pyln.Meter(sr)
    current = meter.integrated_loudness(audio)
    gain = 10.0 ** ((target_lufs - current) / 20.0)
    scaled = np.clip(audio * gain, -0.99, 0.99)
    return scaled.astype(np.float32)


def _write_wav_pcm16(path: Path, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> None:
    pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(path, sr, pcm16)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sine_and_pink_noise_hit_target_lufs_and_true_peak(tmp_path: Path) -> None:
    """Un tono 1 kHz y ruido rosa a niveles conocidos salen a -14 LUFS ±0.5 y <= -1.5 dBTP."""
    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "entrada"
    out_dir = tmp_path / "salida"
    in_dir.mkdir()

    # Tono bajo (-26 LUFS), tono fuerte (-8 LUFS) y ruido rosa (-24 LUFS y -9 LUFS)
    _write_wav_pcm16(in_dir / "tono_bajo.wav", _generate_sine(target_lufs=-26.0))
    _write_wav_pcm16(in_dir / "tono_alto.wav", _generate_sine(target_lufs=-8.0))
    _write_wav_pcm16(in_dir / "ruido_rosa_bajo.wav", _generate_pink_noise(target_lufs=-24.0, seed=1))
    _write_wav_pcm16(in_dir / "ruido_rosa_alto.wav", _generate_pink_noise(target_lufs=-9.0, seed=2))

    hashes_before = {p.name: _sha256(p) for p in in_dir.iterdir()}

    preset = get_preset("Radio Streaming")
    options = ProcessingOptions(
        input_dir=in_dir,
        output_dir=out_dir,
        preset=preset,
        output_format="wav",
        workers=2,
        engine="ffmpeg",
    )
    results, report_path = process_folder(options, binaries=binaries)

    assert len(results) == 4
    assert report_path.is_file()

    for res in results:
        assert res.status == "listo", f"Falló {res.input_path.name}: {res.message}"
        assert res.output_path is not None and res.output_path.is_file()
        # Verificar midiendo independientemente con pyloudnorm + dBTP x4
        metrics = measure_file(res.output_path, binaries)
        assert -14.5 <= metrics.integrated_lufs <= -13.5, (
            f"{res.input_path.name}: {metrics.integrated_lufs:.2f} LUFS fuera de -14 ±0.5"
        )
        assert metrics.true_peak_dbtp <= -1.5, (
            f"{res.input_path.name}: {metrics.true_peak_dbtp:.2f} dBTP supera -1.5 dBTP"
        )

    # Confirmar que ningún original fue modificado
    for name, digest in hashes_before.items():
        assert _sha256(in_dir / name) == digest


def test_already_processed_files_are_skipped(tmp_path: Path) -> None:
    """Un archivo ya procesado (por marca en comentario o sufijo _RADIO) se salta."""
    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "entrada"
    out_dir1 = tmp_path / "salida_1"
    out_dir2 = tmp_path / "salida_2"
    in_dir.mkdir()

    _write_wav_pcm16(in_dir / "cancion.wav", _generate_pink_noise(target_lufs=-20.0, seed=7))
    preset = get_preset("Radio Streaming")

    # Primera pasada: procesa normalmente
    res1, _ = process_folder(
        ProcessingOptions(input_dir=in_dir, output_dir=out_dir1, preset=preset, output_format="mp3"),
        binaries=binaries,
    )
    assert len(res1) == 1
    assert res1[0].status == "listo"

    # También agregamos un archivo nuevo con sufijo _RADIO (sin tag) en out_dir1
    _write_wav_pcm16(out_dir1 / "tema_viejo_RADIO.wav", _generate_sine(target_lufs=-20.0))

    # Segunda pasada sobre out_dir1: ambos deben saltarse
    res2, _ = process_folder(
        ProcessingOptions(input_dir=out_dir1, output_dir=out_dir2, preset=preset, output_format="same"),
        binaries=binaries,
    )
    assert len(res2) == 2
    by_name = {r.input_path.name: r for r in res2}
    assert by_name["cancion.mp3"].status == "saltado"
    assert PROCESSED_TAG_MARKER in by_name["cancion.mp3"].message
    assert by_name["tema_viejo_RADIO.wav"].status == "saltado"
    assert "_RADIO" in by_name["tema_viejo_RADIO.wav"].message
    assert not (out_dir2 / "cancion.mp3").exists()
    assert not (out_dir2 / "tema_viejo_RADIO.wav").exists()


def test_metadata_and_cover_art_survive_processing(tmp_path: Path) -> None:
    """Título, artista, álbum, comentario original y portada sobreviven en MP3 y FLAC."""
    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "entrada"
    out_mp3_dir = tmp_path / "salida_mp3"
    out_flac_dir = tmp_path / "salida_flac"
    in_dir.mkdir()

    # Crear MP3 de entrada con etiquetas completas + portada PNG embebida
    tmp_wav = tmp_path / "source.wav"
    src_mp3 = in_dir / "bolero_clasico.mp3"
    _write_wav_pcm16(tmp_wav, _generate_pink_noise(target_lufs=-22.0, seed=11))
    subprocess.run(
        [
            str(binaries.ffmpeg),
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_wav),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(src_mp3),
        ],
        check=True,
    )

    mp3_file = MP3(src_mp3)
    if mp3_file.tags is None:
        mp3_file.add_tags()
    assert isinstance(mp3_file.tags, ID3)
    mp3_file.tags.add(TIT2(encoding=3, text="Noche de Radio"))
    mp3_file.tags.add(TPE1(encoding=3, text="Orquesta Prueba"))
    mp3_file.tags.add(TALB(encoding=3, text="Grandes Éxitos 1978"))
    mp3_file.tags.add(COMM(encoding=3, lang="spa", desc="", text="Vinilo remasterizado"))
    mp3_file.tags.add(APIC(encoding=3, mime="image/png", type=3, desc="Cover", data=_TINY_PNG))
    mp3_file.save(v2_version=3)

    preset = get_preset("Radio Streaming")

    # 1) Salida en mismo formato (MP3 320k)
    res_mp3, _ = process_folder(
        ProcessingOptions(input_dir=in_dir, output_dir=out_mp3_dir, preset=preset, output_format="same"),
        binaries=binaries,
    )
    assert res_mp3[0].status == "listo"
    out_mp3 = out_mp3_dir / "bolero_clasico.mp3"
    meta_mp3 = extract_metadata(out_mp3)
    assert meta_mp3.title == "Noche de Radio"
    assert meta_mp3.artist == "Orquesta Prueba"
    assert meta_mp3.album == "Grandes Éxitos 1978"
    assert meta_mp3.comment is not None
    assert "Vinilo remasterizado" in meta_mp3.comment
    assert PROCESSED_TAG_MARKER in meta_mp3.comment
    assert meta_mp3.cover_art is not None
    assert meta_mp3.cover_art.data == _TINY_PNG

    # También confirmar sonoridad y techo en MP3 con pérdida
    mp3_metrics = measure_file(out_mp3, binaries)
    assert -14.5 <= mp3_metrics.integrated_lufs <= -13.5
    assert mp3_metrics.true_peak_dbtp <= -1.5

    # 2) Salida convertida a FLAC
    res_flac, _ = process_folder(
        ProcessingOptions(
            input_dir=in_dir,
            output_dir=out_flac_dir,
            preset=preset,
            output_format="flac",
            add_suffix=True,
        ),
        binaries=binaries,
    )
    assert res_flac[0].status == "listo"
    out_flac = out_flac_dir / "bolero_clasico_RADIO.flac"
    assert out_flac.is_file()
    flac_audio = FLAC(out_flac)
    assert flac_audio["title"] == ["Noche de Radio"]
    assert flac_audio["artist"] == ["Orquesta Prueba"]
    assert flac_audio["album"] == ["Grandes Éxitos 1978"]
    assert PROCESSED_TAG_MARKER in flac_audio["comment"][0]
    assert len(flac_audio.pictures) == 1
    assert flac_audio.pictures[0].data == _TINY_PNG


def test_mono_file_stays_mono_and_warns_in_report(tmp_path: Path) -> None:
    """Un archivo mono se mantiene en mono, cumple objetivo y avisa en el reporte CSV."""
    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "entrada"
    out_dir = tmp_path / "salida"
    in_dir.mkdir()

    _write_wav_pcm16(in_dir / "voz_mono.wav", _generate_pink_noise(target_lufs=-23.0, channels=1, seed=99))
    preset = get_preset("Radio Streaming")

    results, report_path = process_folder(
        ProcessingOptions(input_dir=in_dir, output_dir=out_dir, preset=preset, output_format="wav"),
        binaries=binaries,
    )
    assert len(results) == 1
    res = results[0]
    assert res.status == "listo"
    assert res.is_mono is True
    assert "mono" in res.message.lower()

    out_info = probe_audio(out_dir / "voz_mono.wav", binaries.ffprobe)
    assert out_info.channels == 1
    assert out_info.sample_rate == TARGET_SAMPLE_RATE

    metrics = measure_file(out_dir / "voz_mono.wav", binaries)
    assert -14.5 <= metrics.integrated_lufs <= -13.5
    assert metrics.true_peak_dbtp <= -1.5

    with report_path.open("r", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["canales"] == "mono"
    assert "mono" in rows[0]["aviso_o_error"].lower()


def test_same_input_and_output_folder_is_rejected(tmp_path: Path) -> None:
    """Se bloquea usar la misma carpeta de entrada y salida para proteger los originales."""
    import pytest

    folder = tmp_path / "musica"
    folder.mkdir()
    preset = get_preset("Radio Streaming")

    with pytest.raises(ValueError, match="carpeta de salida"):
        process_folder(
            ProcessingOptions(input_dir=folder, output_dir=folder, preset=preset)
        )

