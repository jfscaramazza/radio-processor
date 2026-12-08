"""Pruebas automáticas de Fase 2: motor DSP a medida (NumPy/SciPy) y pipeline completo."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
from mutagen.id3 import APIC, COMM, ID3, TALB, TIT2, TPE1
from mutagen.mp3 import MP3

from radio_processor import PROCESSED_TAG_MARKER, TARGET_SAMPLE_RATE
from radio_processor.batch import process_folder
from radio_processor.config import ProcessingOptions, get_preset
from radio_processor.dsp_engine import (
    apply_deesser,
    apply_highpass_butterworth,
    apply_multiband_compressor,
    apply_slow_agc,
    apply_true_peak_limiter,
    compute_active_rms_db,
    process_audio_chain,
    split_linkwitz_riley_bands,
)
from radio_processor.ffmpeg_utils import find_ffmpeg_binaries, probe_audio
from radio_processor.metadata import extract_metadata
from radio_processor.metering import measure_array, measure_file, measure_true_peak_dbtp
from tests.test_phase1 import _TINY_PNG, _generate_pink_noise, _generate_sine, _write_wav_pcm16


def test_lr4_five_band_crossover_sums_flat() -> None:
    """Los 4 crossovers Linkwitz-Riley de 4.º orden suman con respuesta plana (<0.05 dB)."""
    n = 16384
    impulse = np.zeros((n, 2), dtype=np.float64)
    impulse[0, :] = 1.0

    bands = split_linkwitz_riley_bands(
        impulse,
        crossovers_hz=(120.0, 400.0, 1600.0, 6000.0),
        sample_rate=TARGET_SAMPLE_RATE,
    )
    assert len(bands) == 5

    summed = sum(bands)
    spectrum = np.abs(np.fft.rfft(summed[:, 0]))
    freqs = np.fft.rfftfreq(n, d=1.0 / TARGET_SAMPLE_RATE)
    audible = (freqs >= 20.0) & (freqs <= 20000.0)
    ripple_db = 20.0 * np.log10(np.maximum(spectrum[audible], 1e-12))
    assert float(np.max(np.abs(ripple_db))) < 0.05


def test_highpass_30hz_attenuates_subsonic_and_preserves_midband() -> None:
    """El pasa-altos Butterworth 12 dB/oct a 30 Hz atenúa 15 Hz y deja intacto 1 kHz."""
    sr = TARGET_SAMPLE_RATE
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sub = np.column_stack([np.sin(2 * np.pi * 15.0 * t), np.sin(2 * np.pi * 15.0 * t)])
    mid = np.column_stack([np.sin(2 * np.pi * 1000.0 * t), np.sin(2 * np.pi * 1000.0 * t)])

    sub_out = apply_highpass_butterworth(sub, cutoff_hz=30.0, sample_rate=sr)
    mid_out = apply_highpass_butterworth(mid, cutoff_hz=30.0, sample_rate=sr)

    # Descartar transitorio inicial (0.2 s)
    s0 = int(0.2 * sr)
    sub_gain_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(sub_out[s0:] ** 2)) / np.sqrt(np.mean(sub[s0:] ** 2)))
    )
    mid_gain_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(mid_out[s0:] ** 2)) / np.sqrt(np.mean(mid[s0:] ** 2)))
    )
    # A 1 octava bajo 30 Hz (15 Hz), un Butterworth 12 dB/oct atenúa ~12.3 dB
    assert -14.0 <= sub_gain_db <= -10.5
    assert abs(mid_gain_db) < 0.1


def test_slow_agc_respects_gain_limits_and_silence_gate() -> None:
    """El AGC lento acerca la señal a -18 LUFS respetando ±6 dB (o ±9 dB en Fuerte)."""
    preset_std = get_preset("Radio Streaming")
    preset_loud = get_preset("Fuerte")

    quiet = _generate_pink_noise(duration_s=8.0, target_lufs=-30.0, seed=10)
    loud = _generate_pink_noise(duration_s=8.0, target_lufs=-8.0, seed=11)

    quiet_out, quiet_gain = apply_slow_agc(quiet, preset_std.agc, TARGET_SAMPLE_RATE)
    loud_out, loud_gain = apply_slow_agc(loud, preset_std.agc, TARGET_SAMPLE_RATE)
    quiet_fuerte, quiet_fuerte_gain = apply_slow_agc(quiet, preset_loud.agc, TARGET_SAMPLE_RATE)

    # En Radio Streaming (±6 dB): debe subir cerca de +6 dB y bajar cerca de -6 dB
    assert 5.0 <= quiet_gain <= 6.05
    assert -6.05 <= loud_gain <= -5.0
    assert measure_array(quiet_out, TARGET_SAMPLE_RATE).integrated_lufs > -25.0
    assert measure_array(loud_out, TARGET_SAMPLE_RATE).integrated_lufs < -13.0

    # En Fuerte (±9 dB): debe poder subir hasta +9 dB
    assert 8.0 <= quiet_fuerte_gain <= 9.05
    assert measure_array(quiet_fuerte, TARGET_SAMPLE_RATE).integrated_lufs > -22.0


def test_multiband_stereo_link_and_max_reduction_limits() -> None:
    """El multibanda aplica reducción enlazada en L/R y respeta los topes por banda."""
    preset_std = get_preset("Radio Streaming")
    preset_soft = get_preset("Suave")

    # Señal estéreo asimétrica (canal L fuerte, canal R 6 dB abajo) para probar enlace estéreo
    pink_mono = _generate_pink_noise(duration_s=5.0, target_lufs=-14.0, channels=1, seed=21)
    asym = np.column_stack([pink_mono, pink_mono * 0.5]).astype(np.float64)
    ref_rms = compute_active_rms_db(asym, TARGET_SAMPLE_RATE)

    out_std, red_std = apply_multiband_compressor(asym, preset_std.multiband, ref_rms)
    _, red_soft = apply_multiband_compressor(asym, preset_soft.multiband, ref_rms)

    # Respetar estrictamente el máximo de reducción por banda
    for band_cfg in preset_std.multiband.bands:
        assert 0.0 <= red_std[band_cfg.name] <= band_cfg.max_reduction_db + 0.05
    for band_cfg in preset_soft.multiband.bands:
        assert 0.0 <= red_soft[band_cfg.name] <= band_cfg.max_reduction_db + 0.05

    # Enlace estéreo exacto: la relación RMS L/R debe seguir siendo exactamente 2.0 (6 dB)
    ratio_lr = float(np.sqrt(np.mean(out_std[:, 0] ** 2)) / np.sqrt(np.mean(out_std[:, 1] ** 2)))
    assert abs(ratio_lr - 2.0) < 1e-4


def test_deesser_attenuates_sibilance_within_3db_cap() -> None:
    """El de-esser atenúa ráfagas de 6.5 kHz hasta máx. 3 dB y deja 500 Hz intacto."""
    preset = get_preset("Radio Streaming")
    sr = TARGET_SAMPLE_RATE
    t = np.arange(sr * 3, dtype=np.float64) / sr

    sib = np.column_stack([0.2 * np.sin(2 * np.pi * 6500.0 * t)] * 2)
    mid = np.column_stack([0.2 * np.sin(2 * np.pi * 500.0 * t)] * 2)

    sib_out, sib_red = apply_deesser(sib, preset.deesser, sr)
    mid_out, mid_red = apply_deesser(mid, preset.deesser, sr)

    assert 0.5 < sib_red <= preset.deesser.max_reduction_db + 0.05
    assert mid_red < 0.05
    assert float(np.sqrt(np.mean(sib_out ** 2))) < float(np.sqrt(np.mean(sib ** 2)))
    assert abs(float(np.sqrt(np.mean(mid_out ** 2)) - np.sqrt(np.mean(mid ** 2)))) < 1e-3


def test_true_peak_limiter_enforces_ceiling_on_hot_transients() -> None:
    """El limitador x4 con lookahead de 5 ms mantiene picos extremos <= -1.5 dBTP."""
    sr = TARGET_SAMPLE_RATE
    audio = _generate_pink_noise(duration_s=3.0, target_lufs=-16.0, seed=33).astype(np.float64)
    # Inyectar transitorios muy calientes (+6 dBFS) y picos inter-muestra
    audio[sr : sr + 8, :] = 2.0
    audio[sr + 2000, :] = 1.8
    audio[sr + 2001, :] = 1.8

    assert measure_true_peak_dbtp(audio) > 5.0
    limited, max_red = apply_true_peak_limiter(audio, ceiling_dbtp=-1.5, sample_rate=sr)
    tp_after = measure_true_peak_dbtp(limited)

    assert max_red > 5.0
    assert tp_after <= -1.5, f"Pico verdadero tras limitador fue {tp_after:.2f} dBTP (> -1.5)"


def test_phase2_presets_hit_exact_targets_in_memory() -> None:
    """Los 3 presets (Radio Streaming, Suave, Fuerte) cumplen sus objetivos LUFS y dBTP."""
    pink = _generate_pink_noise(duration_s=8.0, target_lufs=-24.0, seed=55)

    for preset_name in ("Radio Streaming", "Suave", "Fuerte"):
        preset = get_preset(preset_name)
        out, diag = process_audio_chain(pink, preset=preset, sample_rate=TARGET_SAMPLE_RATE)
        metrics = measure_array(out, sample_rate=TARGET_SAMPLE_RATE)

        assert abs(metrics.integrated_lufs - preset.target_lufs) <= 0.5, (
            f"{preset_name}: {metrics.integrated_lufs:.2f} LUFS != {preset.target_lufs:.1f} ±0.5"
        )
        assert metrics.true_peak_dbtp <= preset.true_peak_dbtp, (
            f"{preset_name}: {metrics.true_peak_dbtp:.2f} dBTP > {preset.true_peak_dbtp:.1f}"
        )
        assert len(diag.band_max_reduction_db) == 5


def test_phase2_end_to_end_tone_pink_metadata_skip_and_mono(tmp_path: Path) -> None:
    """Prueba completa Fase 2 por lotes: tono, ruido rosa, MP3 con metadatos, salto y mono."""
    binaries = find_ffmpeg_binaries()
    in_dir = tmp_path / "entrada"
    out_dir = tmp_path / "salida"
    out_dir_2 = tmp_path / "salida_segunda_pasada"
    in_dir.mkdir()

    # 1. Tono 1 kHz bajo y ruido rosa fuerte (WAV)
    _write_wav_pcm16(in_dir / "tono_1khz.wav", _generate_sine(target_lufs=-25.0))
    _write_wav_pcm16(in_dir / "ruido_rosa.wav", _generate_pink_noise(target_lufs=-8.0, seed=77))
    # 2. Archivo mono
    _write_wav_pcm16(in_dir / "locucion_mono.wav", _generate_pink_noise(target_lufs=-22.0, channels=1, seed=88))

    # 3. MP3 con metadatos y portada
    tmp_wav = tmp_path / "src.wav"
    src_mp3 = in_dir / "salsa_clasica.mp3"
    _write_wav_pcm16(tmp_wav, _generate_pink_noise(target_lufs=-23.0, seed=99))
    subprocess.run(
        [str(binaries.ffmpeg), "-y", "-v", "error", "-i", str(tmp_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(src_mp3)],
        check=True,
    )
    mp3_file = MP3(src_mp3)
    if mp3_file.tags is None:
        mp3_file.add_tags()
    assert isinstance(mp3_file.tags, ID3)
    mp3_file.tags.add(TIT2(encoding=3, text="Sonido de Radio"))
    mp3_file.tags.add(TPE1(encoding=3, text="Banda Fase 2"))
    mp3_file.tags.add(TALB(encoding=3, text="Álbum Master"))
    mp3_file.tags.add(COMM(encoding=3, lang="spa", desc="", text="Original limpio"))
    mp3_file.tags.add(APIC(encoding=3, mime="image/png", type=3, desc="Cover", data=_TINY_PNG))
    mp3_file.save(v2_version=3)

    preset = get_preset("Radio Streaming")
    results, report_path = process_folder(
        ProcessingOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            preset=preset,
            output_format="same",
            workers=2,
            engine="dsp",
        ),
        binaries=binaries,
    )

    assert len(results) == 4
    assert report_path.is_file()
    by_name = {r.input_path.name: r for r in results}

    for name, res in by_name.items():
        assert res.status == "listo", f"Falló {name}: {res.message}"
        assert res.output_path is not None and res.output_path.is_file()
        metrics = measure_file(res.output_path, binaries)
        assert -14.5 <= metrics.integrated_lufs <= -13.5, (
            f"{name}: {metrics.integrated_lufs:.2f} LUFS fuera de -14 ±0.5"
        )
        assert metrics.true_peak_dbtp <= -1.5, (
            f"{name}: {metrics.true_peak_dbtp:.2f} dBTP supera -1.5 dBTP"
        )

    # Verificar mono preservado
    mono_info = probe_audio(out_dir / "locucion_mono.wav", binaries.ffprobe)
    assert mono_info.channels == 1
    assert by_name["locucion_mono.wav"].is_mono is True

    # Verificar metadatos y portada sobrevivieron
    meta_out = extract_metadata(out_dir / "salsa_clasica.mp3")
    assert meta_out.title == "Sonido de Radio"
    assert meta_out.artist == "Banda Fase 2"
    assert meta_out.album == "Álbum Master"
    assert meta_out.comment is not None and "Original limpio" in meta_out.comment
    assert PROCESSED_TAG_MARKER in meta_out.comment
    assert meta_out.cover_art is not None and meta_out.cover_art.data == _TINY_PNG

    # Segunda pasada sobre salida: todos deben saltarse
    results_2, _ = process_folder(
        ProcessingOptions(
            input_dir=out_dir,
            output_dir=out_dir_2,
            preset=preset,
            output_format="same",
            engine="dsp",
        ),
        binaries=binaries,
    )
    assert len(results_2) == 4
    assert all(r.status == "saltado" for r in results_2)
