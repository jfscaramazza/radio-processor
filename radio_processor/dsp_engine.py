"""Motor DSP a medida en NumPy/SciPy (Fase 2) estilo Stereo Tool.

Orden exacto de la cadena:
1. Entrada PCM float32/float64 a 48 kHz (mono o estéreo).
2. Pasa-altos Butterworth 12 dB/oct (2.º orden) a 30 Hz.
3. AGC lento (-18 LUFS de corto plazo, ±6 dB o ±9 dB, cambios suaves en segundos).
4. Ecualización estándar de 6 bandas biquad + pasa-bajos suave a 16 kHz (opcional).
5. Compresor multibanda de 5 bandas con crossovers Linkwitz-Riley de 4.º orden
   (120 Hz, 400 Hz, 1.6 kHz, 6 kHz), rodilla suave de 6 dB y detección RMS con enlace estéreo.
6. De-esser suave en 5–8 kHz (reducción máxima configurable, por defecto 3 dB).
7. Limitador de pico verdadero con lookahead de 5 ms y sobremuestreo x4.
8. Normalización final en dos pasadas al objetivo LUFS integrado (pyloudnorm),
   usando el limitador de pico verdadero si el techo es superado en vez de recortar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt

from . import TARGET_SAMPLE_RATE
from .config import (
    AGCConfig,
    DeclipperConfig,
    DeEsserConfig,
    EQConfig,
    LimiterConfig,
    MultibandBandConfig,
    MultibandConfig,
    Preset,
    SoftClipperConfig,
    StereoWidenerConfig,
)
from .metering import LoudnessMetrics, measure_array, measure_true_peak_dbtp

# Coeficientes exactos ITU-R BS.1770-4 de ponderación K a 48 kHz
_K_WEIGHT_SOS_48K = np.array(
    [
        # Etapa 1: filtro shelving pre-ponderación (+4 dB agudos)
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
        # Etapa 2: filtro pasa-altos RLB (~38 Hz)
        [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
    ],
    dtype=np.float64,
)


@dataclass
class DSPDiagnostics:
    declipped_samples: int
    agc_mean_gain_db: float
    post_agc_rms_db: float
    band_max_reduction_db: dict[str, float]
    deesser_max_reduction_db: float
    limiter_max_reduction_db: float
    final_linear_gain_db: float
    final_metrics: LoudnessMetrics


def _ensure_2d(audio: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, np.newaxis], True
    return arr, False


def _restore_shape(audio_2d: np.ndarray, was_1d: bool) -> np.ndarray:
    return audio_2d[:, 0] if was_1d else audio_2d


def _db_to_lin(db: float) -> float:
    return math.pow(10.0, db / 20.0)


# ---------------------------------------------------------------------------
# Etapa 1b: Declipper básico (reconstrucción por spline cúbico en tramos planos)
# ---------------------------------------------------------------------------
def apply_declipper(
    audio: np.ndarray,
    config: DeclipperConfig | None = None,
) -> tuple[np.ndarray, int]:
    """Detecta tramos planos recortados cerca de ±1.0 y reconstruye la cresta del pico."""
    cfg = config or DeclipperConfig()
    data, was_1d = _ensure_2d(audio)
    out = data.copy()
    if not cfg.enabled or out.shape[0] < 16:
        return _restore_shape(out, was_1d), 0

    repaired_total = 0
    thresh = float(cfg.threshold)

    for ch in range(out.shape[1]):
        sig = out[:, ch]
        abs_sig = np.abs(sig)
        if float(np.max(abs_sig)) < thresh:
            continue

        # Detectar muestras en meseta plana cerca del tope digital
        flat = np.zeros_like(sig, dtype=bool)
        diff = np.abs(np.diff(sig))
        is_flat_pair = (diff < 1e-4) & (abs_sig[:-1] >= thresh) & (abs_sig[1:] >= thresh)
        flat[:-1] |= is_flat_pair
        flat[1:] |= is_flat_pair

        if not np.any(flat):
            continue

        # Localizar inicios y finales de cada segmento recortado
        padded = np.concatenate(([False], flat, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])

        for start, end in zip(starts, ends):
            length = int(end - start)
            if length < 2 or length > 256:
                continue
            left_idx = np.arange(max(0, start - 4), start)
            right_idx = np.arange(end, min(sig.shape[0], end + 4))
            if left_idx.size < 2 or right_idx.size < 2:
                continue

            anchor_x = np.concatenate([left_idx, right_idx]).astype(np.float64)
            anchor_y = np.concatenate([sig[left_idx], sig[right_idx]])
            spline = CubicSpline(anchor_x, anchor_y, bc_type="natural")
            interp_x = np.arange(start, end, dtype=np.float64)
            repaired = np.clip(spline(interp_x), -2.0, 2.0)

            # Solo aplicar si la curva reconstruida restaura energía por encima de la meseta
            sign_mean = float(np.sign(np.mean(sig[start:end])))
            if sign_mean != 0.0:
                sig[start:end] = np.where(
                    repaired * sign_mean > sig[start:end] * sign_mean,
                    repaired,
                    sig[start:end],
                )
                repaired_total += length

    return _restore_shape(out, was_1d), repaired_total


# ---------------------------------------------------------------------------
# Etapa 2: Pasa-altos Butterworth 12 dB/oct (2.º orden)
# ---------------------------------------------------------------------------
def apply_highpass_butterworth(
    audio: np.ndarray,
    cutoff_hz: float = 30.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Aplica filtro pasa-altos Butterworth de 2.º orden (12 dB/oct)."""
    if cutoff_hz <= 0.0:
        return np.asarray(audio, dtype=np.float64).copy()
    data, was_1d = _ensure_2d(audio)
    sos = butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    out = sosfilt(sos, data, axis=0)
    return _restore_shape(out, was_1d)


# ---------------------------------------------------------------------------
# Etapa 3: AGC lento (corto plazo -18 LUFS, ±6/±9 dB, sin bombeo)
# ---------------------------------------------------------------------------
def _k_weight_signal(audio_2d: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == TARGET_SAMPLE_RATE:
        return sosfilt(_K_WEIGHT_SOS_48K, audio_2d, axis=0)
    # Respaldo aproximado para otras frecuencias de muestreo
    hp = butter(2, 38.0, btype="highpass", fs=sample_rate, output="sos")
    shelf = _biquad_high_shelf(1681.97, 4.0, 0.7071, sample_rate)
    sos = np.vstack([shelf, hp])
    return sosfilt(sos, audio_2d, axis=0)


def apply_slow_agc(
    audio: np.ndarray,
    config: AGCConfig,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, float]:
    """AGC lento basado en sonoridad de corto plazo (3 s, ponderación K).

    Mantiene la ganancia congelada por debajo de la compuerta de silencio para
    no levantar ruido de fondo en pausas o fundidos.
    """
    data, was_1d = _ensure_2d(audio)
    n_samples, n_channels = data.shape
    if n_samples == 0:
        return _restore_shape(data.copy(), was_1d), 0.0

    # 1. Ponderación K y potencia enlazada (BS.1770-4)
    weighted = _k_weight_signal(data, sample_rate)
    power = np.sum(weighted * weighted, axis=1)

    # 2. Bloques de 20 ms (50 cuadros/s) para cálculo rápido y estable
    hop = max(1, int(round(0.020 * sample_rate)))
    n_frames = max(1, math.ceil(n_samples / hop))
    pad = n_frames * hop - n_samples
    if pad > 0:
        power_padded = np.pad(power, (0, pad), mode="edge")
    else:
        power_padded = power
    frame_power = power_padded.reshape(n_frames, hop).mean(axis=1)

    # 3. Ventana de corto plazo de 3.0 segundos (150 cuadros de 20 ms)
    st_frames = max(1, min(n_frames, int(round(3.0 / 0.020))))
    st_power = uniform_filter1d(frame_power, size=st_frames, mode="nearest")
    st_lufs = -0.691 + 10.0 * np.log10(np.maximum(st_power, 1e-12))

    # 4. Ganancia inicial basada en la mediana activa para arrancar sin saltos
    active_mask = st_lufs > config.gate_lufs
    if not np.any(active_mask):
        return _restore_shape(data.copy(), was_1d), 0.0

    initial_lufs = float(np.median(st_lufs[active_mask]))
    init_gain_db = float(
        np.clip(config.target_lufs - initial_lufs, config.min_gain_db, config.max_gain_db)
    )

    # 5. Suavizado asimétrico lento en segundos (sin bombeo audible)
    dt = hop / float(sample_rate)
    alpha_att = math.exp(-dt / max(0.1, config.attack_s))
    alpha_rel = math.exp(-dt / max(0.1, config.release_s))
    gate_low = config.gate_lufs
    gate_high = config.gate_lufs + 8.0

    gain_db_frames = np.empty(n_frames, dtype=np.float64)
    current_gain = init_gain_db
    min_g = config.min_gain_db
    max_g = config.max_gain_db
    target = config.target_lufs

    for idx in range(n_frames):
        lvl = float(st_lufs[idx])
        if lvl <= gate_low:
            # Silencio / pausa: mantener la ganancia actual sin subir ruido
            target_gain = current_gain
        else:
            desired = target - lvl
            if desired < min_g:
                desired = min_g
            elif desired > max_g:
                desired = max_g

            if lvl < gate_high:
                blend = (lvl - gate_low) / (gate_high - gate_low)
                target_gain = current_gain + blend * (desired - current_gain)
            else:
                target_gain = desired

        if target_gain < current_gain:
            current_gain = alpha_att * current_gain + (1.0 - alpha_att) * target_gain
        else:
            current_gain = alpha_rel * current_gain + (1.0 - alpha_rel) * target_gain
        gain_db_frames[idx] = current_gain

    # 6. Interpolar a frecuencia de muestreo y aplicar
    frame_centers = (np.arange(n_frames, dtype=np.float64) + 0.5) * hop
    sample_positions = np.arange(n_samples, dtype=np.float64)
    gain_db_samples = np.interp(sample_positions, frame_centers, gain_db_frames)
    gain_lin = np.power(10.0, gain_db_samples / 20.0)

    out = data * gain_lin[:, np.newaxis]
    mean_gain = float(np.mean(gain_db_frames[active_mask]))
    return _restore_shape(out, was_1d), mean_gain


# ---------------------------------------------------------------------------
# Etapa 4: Ecualización estándar (biquads RBJ + pasa-bajos suave a 16 kHz)
# ---------------------------------------------------------------------------
def _biquad_peaking(freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a_amp = math.pow(10.0, gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_low_shelf(freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a_amp = math.pow(10.0, gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_high_shelf(freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a_amp = math.pow(10.0, gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_standard_eq(
    audio: np.ndarray,
    eq_config: EQConfig,
    lowpass_hz: float | None = 16000.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Aplica los biquads de EQ estándar y el pasa-bajos suave opcional a 16 kHz."""
    data, was_1d = _ensure_2d(audio)
    sections: list[np.ndarray] = [
        _biquad_low_shelf(
            eq_config.low_shelf.freq, eq_config.low_shelf.gain_db, eq_config.low_shelf.q, sample_rate
        )
    ]
    for band in eq_config.peaking:
        sections.append(_biquad_peaking(band.freq, band.gain_db, band.q, sample_rate))
    sections.append(
        _biquad_high_shelf(
            eq_config.high_shelf.freq,
            eq_config.high_shelf.gain_db,
            eq_config.high_shelf.q,
            sample_rate,
        )
    )
    if lowpass_hz is not None and 0.0 < lowpass_hz < (sample_rate * 0.49):
        sections.append(butter(2, lowpass_hz, btype="lowpass", fs=sample_rate, output="sos"))

    sos = np.vstack(sections)
    out = sosfilt(sos, data, axis=0)
    return _restore_shape(out, was_1d)


# ---------------------------------------------------------------------------
# Etapa 5: Compresor multibanda de 5 bandas (Crossovers Linkwitz-Riley 4.º orden)
# ---------------------------------------------------------------------------
def _lr4_pair_and_allpass(
    cutoff_hz: float, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve (sos_lp4, sos_hp4, sos_ap2) donde LP4 + HP4 == AP2 con suma plana 0 dB."""
    lp2 = butter(2, cutoff_hz, btype="lowpass", fs=sample_rate, output="sos")
    hp2 = butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    lp4 = np.vstack([lp2, lp2])
    hp4 = np.vstack([hp2, hp2])
    a1 = float(lp2[0, 4])
    a2 = float(lp2[0, 5])
    ap2 = np.array([[a2, a1, 1.0, 1.0, a1, a2]], dtype=np.float64)
    return lp4, hp4, ap2


def split_linkwitz_riley_bands(
    audio: np.ndarray,
    crossovers_hz: tuple[float, ...] = (120.0, 400.0, 1600.0, 6000.0),
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> list[np.ndarray]:
    """Divide la señal en N+1 bandas usando crossovers LR4 (24 dB/oct) compensados en fase.

    Con 0 dB de reducción de ganancia, la suma de todas las bandas es completamente plana
    (0.00 dB de rizado) de 20 Hz a 20 kHz.
    """
    data, was_1d = _ensure_2d(audio)
    bands: list[np.ndarray] = []
    remainder = data

    for fc in crossovers_hz:
        lp4, hp4, ap2 = _lr4_pair_and_allpass(fc, sample_rate)
        # Compensar fase de las bandas inferiores ya extraídas para que sumen en fase exacta
        for idx in range(len(bands)):
            bands[idx] = sosfilt(ap2, bands[idx], axis=0)
        low_band = sosfilt(lp4, remainder, axis=0)
        remainder = sosfilt(hp4, remainder, axis=0)
        bands.append(low_band)

    bands.append(remainder)
    return [_restore_shape(b, was_1d) for b in bands]


def _soft_knee_gain_reduction_db(
    level_db: np.ndarray,
    threshold_db: float,
    ratio: float,
    knee_db: float,
    max_reduction_db: float,
) -> np.ndarray:
    """Curva de reducción de ganancia con rodilla suave (soft knee) y tope máximo."""
    if ratio <= 1.0 or max_reduction_db <= 0.0:
        return np.zeros_like(level_db, dtype=np.float64)

    slope = (1.0 / ratio) - 1.0  # negativo
    over = level_db - threshold_db
    half_knee = knee_db * 0.5

    gr = np.zeros_like(level_db, dtype=np.float64)
    if knee_db > 0.0:
        in_knee = (over > -half_knee) & (over < half_knee)
        above = over >= half_knee
        gr[in_knee] = slope * np.square(over[in_knee] + half_knee) / (2.0 * knee_db)
        gr[above] = slope * over[above]
    else:
        above = over > 0.0
        gr[above] = slope * over[above]

    return np.maximum(gr, -abs(max_reduction_db))


def _smooth_gain_reduction_db(
    target_gr_db: np.ndarray,
    attack_ms: float,
    release_ms: float,
    dt_s: float,
) -> np.ndarray:
    """Suavizador balístico de ataque y release sobre la curva de reducción en dB."""
    alpha_att = math.exp(-dt_s / max(1e-4, attack_ms / 1000.0))
    alpha_rel = math.exp(-dt_s / max(1e-4, release_ms / 1000.0))

    n = target_gr_db.shape[0]
    out = np.empty(n, dtype=np.float64)
    env = float(target_gr_db[0])
    for i in range(n):
        t = float(target_gr_db[i])
        if t < env:  # atacando (más reducción, más negativo)
            env = alpha_att * env + (1.0 - alpha_att) * t
        else:  # soltando (regresando hacia 0 dB)
            env = alpha_rel * env + (1.0 - alpha_rel) * t
        out[i] = env
    return out


def _compress_band_rms_linked(
    band_2d: np.ndarray,
    threshold_db: float,
    band_cfg: MultibandBandConfig,
    knee_db: float,
    sample_rate: int,
) -> tuple[np.ndarray, float]:
    """Comprime una banda con detección RMS enlazada en estéreo y rodilla suave."""
    n_samples = band_2d.shape[0]
    if n_samples == 0 or band_cfg.max_reduction_db <= 0.0:
        return band_2d.copy(), 0.0

    # Potencia promedio entre L y R (enlace estéreo exacto)
    power = np.mean(band_2d * band_2d, axis=1)

    # Ventana RMS de 10 ms muestreada cada 1 ms (1000 Hz de tasa de control)
    rms_win = max(1, int(round(0.010 * sample_rate)))
    rms_power = uniform_filter1d(power, size=rms_win, mode="nearest")

    hop = max(1, int(round(0.001 * sample_rate)))
    n_frames = max(1, math.ceil(n_samples / hop))
    pad = n_frames * hop - n_samples
    if pad > 0:
        rms_padded = np.pad(rms_power, (0, pad), mode="edge")
    else:
        rms_padded = rms_power
    frame_power = rms_padded.reshape(n_frames, hop).mean(axis=1)
    level_db = 10.0 * np.log10(np.maximum(frame_power, 1e-12))

    raw_gr_db = _soft_knee_gain_reduction_db(
        level_db=level_db,
        threshold_db=threshold_db,
        ratio=band_cfg.ratio,
        knee_db=knee_db,
        max_reduction_db=band_cfg.max_reduction_db,
    )
    smoothed_gr_db = _smooth_gain_reduction_db(
        target_gr_db=raw_gr_db,
        attack_ms=band_cfg.attack_ms,
        release_ms=band_cfg.release_ms,
        dt_s=hop / float(sample_rate),
    )

    # Respetar estrictamente el límite máximo de reducción
    smoothed_gr_db = np.clip(smoothed_gr_db, -abs(band_cfg.max_reduction_db), 0.0)

    frame_centers = (np.arange(n_frames, dtype=np.float64) + 0.5) * hop
    sample_positions = np.arange(n_samples, dtype=np.float64)
    gr_samples_db = np.interp(sample_positions, frame_centers, smoothed_gr_db)
    gain_lin = np.power(10.0, gr_samples_db / 20.0)

    max_red_db = float(-np.min(smoothed_gr_db))
    return band_2d * gain_lin[:, np.newaxis], max_red_db


def compute_active_rms_db(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> float:
    """Mide el nivel RMS activo (ignorando silencios < -50 dBFS) de referencia tras el AGC."""
    data, _ = _ensure_2d(audio)
    n_samples = data.shape[0]
    if n_samples == 0:
        return -18.0
    power = np.mean(data * data, axis=1)
    hop = max(1, int(round(0.050 * sample_rate)))
    n_frames = max(1, n_samples // hop)
    trimmed = power[: n_frames * hop].reshape(n_frames, hop).mean(axis=1)
    frame_db = 10.0 * np.log10(np.maximum(trimmed, 1e-12))
    active = frame_db[frame_db > -50.0]
    if active.size == 0:
        return float(10.0 * math.log10(max(float(np.mean(power)), 1e-12)))
    return float(np.median(active))


def apply_multiband_compressor(
    audio: np.ndarray,
    config: MultibandConfig,
    reference_rms_db: float,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, dict[str, float]]:
    """Aplica el compresor multibanda de 5 bandas LR4 con umbrales relativos al nivel post-AGC."""
    data, was_1d = _ensure_2d(audio)
    if len(config.bands) != len(config.crossovers_hz) + 1:
        raise ValueError(
            "La cantidad de bandas del multibanda debe ser igual a (crossovers + 1)."
        )

    # Extraer y comprimir banda por banda (matemáticamente idéntico a split_linkwitz_riley_bands,
    # pero evita mantener las 5 bandas float64 completas a la vez en archivos de hasta 1 hora).
    lr_stages = [_lr4_pair_and_allpass(fc, sample_rate) for fc in config.crossovers_hz]
    summed = np.zeros_like(data, dtype=np.float64)
    max_reductions: dict[str, float] = {}
    remainder = data

    for idx, (lp4, hp4, _) in enumerate(lr_stages):
        band_audio = sosfilt(lp4, remainder, axis=0)
        for _, _, ap2 in lr_stages[idx + 1 :]:
            band_audio = sosfilt(ap2, band_audio, axis=0)
        remainder = sosfilt(hp4, remainder, axis=0)

        band_cfg = config.bands[idx]
        band_threshold_db = reference_rms_db + band_cfg.threshold_offset_db
        compressed, max_red = _compress_band_rms_linked(
            band_2d=band_audio,
            threshold_db=band_threshold_db,
            band_cfg=band_cfg,
            knee_db=config.knee_db,
            sample_rate=sample_rate,
        )
        summed += compressed
        max_reductions[band_cfg.name] = max_red
        del band_audio, compressed

    last_cfg = config.bands[-1]
    last_threshold_db = reference_rms_db + last_cfg.threshold_offset_db
    compressed, max_red = _compress_band_rms_linked(
        band_2d=remainder,
        threshold_db=last_threshold_db,
        band_cfg=last_cfg,
        knee_db=config.knee_db,
        sample_rate=sample_rate,
    )
    summed += compressed
    max_reductions[last_cfg.name] = max_red
    del remainder, compressed

    return _restore_shape(summed, was_1d), max_reductions


# ---------------------------------------------------------------------------
# Etapa 6: De-esser suave en 5–8 kHz (reducción máxima 3 dB)
# ---------------------------------------------------------------------------
def apply_deesser(
    audio: np.ndarray,
    config: DeEsserConfig,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, float]:
    """De-esser dinámico de banda dividida en 5–8 kHz (reducción máx. configurable).

    Solo atenúa la banda de sibilancia cuando su energía supera el umbral relativo
    a la señal de banda ancha, dejando intacto el resto del espectro.
    """
    data, was_1d = _ensure_2d(audio)
    n_samples = data.shape[0]
    if n_samples == 0 or config.max_reduction_db <= 0.0:
        return _restore_shape(data.copy(), was_1d), 0.0

    # Extraer banda de sibilancia 5–8 kHz
    bp_sos = butter(
        4,
        [config.low_hz, config.high_hz],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    sib_band = sosfilt(bp_sos, data, axis=0)

    # Envolvente RMS de sibilancia vs. banda ancha en bloques de 1 ms
    rms_win = max(1, int(round(0.005 * sample_rate)))
    sib_pow = uniform_filter1d(np.mean(sib_band * sib_band, axis=1), size=rms_win, mode="nearest")
    full_pow = uniform_filter1d(np.mean(data * data, axis=1), size=rms_win, mode="nearest")

    hop = max(1, int(round(0.001 * sample_rate)))
    n_frames = max(1, math.ceil(n_samples / hop))
    pad = n_frames * hop - n_samples
    if pad > 0:
        sib_p = np.pad(sib_pow, (0, pad), mode="edge").reshape(n_frames, hop).mean(axis=1)
        full_p = np.pad(full_pow, (0, pad), mode="edge").reshape(n_frames, hop).mean(axis=1)
    else:
        sib_p = sib_pow.reshape(n_frames, hop).mean(axis=1)
        full_p = full_pow.reshape(n_frames, hop).mean(axis=1)

    sib_db = 10.0 * np.log10(np.maximum(sib_p, 1e-12))
    full_db = 10.0 * np.log10(np.maximum(full_p, 1e-12))

    # Umbral relativo: actúa cuando 5–8 kHz supera (banda ancha - 10 dB) y está sobre -45 dBFS
    relative_excess_db = sib_db - (full_db - 10.0)
    raw_gr_db = _soft_knee_gain_reduction_db(
        level_db=relative_excess_db,
        threshold_db=0.0,
        ratio=3.0,
        knee_db=4.0,
        max_reduction_db=config.max_reduction_db,
    )
    # Silenciar acción debajo del piso de ruido
    raw_gr_db = np.where(sib_db < -45.0, 0.0, raw_gr_db)

    smoothed_gr_db = _smooth_gain_reduction_db(
        target_gr_db=raw_gr_db,
        attack_ms=2.0,
        release_ms=40.0,
        dt_s=hop / float(sample_rate),
    )
    smoothed_gr_db = np.clip(smoothed_gr_db, -abs(config.max_reduction_db), 0.0)

    frame_centers = (np.arange(n_frames, dtype=np.float64) + 0.5) * hop
    sample_positions = np.arange(n_samples, dtype=np.float64)
    gr_samples_db = np.interp(sample_positions, frame_centers, smoothed_gr_db)
    gain_lin = np.power(10.0, gr_samples_db / 20.0)

    # Cuando gain_lin == 1.0, la señal pasa sin alteración; cuando < 1.0, atenúa solo 5–8 kHz
    out = data + (gain_lin - 1.0)[:, np.newaxis] * sib_band
    max_red_db = float(-np.min(smoothed_gr_db))
    return _restore_shape(out, was_1d), max_red_db


# ---------------------------------------------------------------------------
# Etapa 6b: Expansor estéreo suave (graves centrados en mono)
# ---------------------------------------------------------------------------
def apply_stereo_widener(
    audio: np.ndarray,
    config: StereoWidenerConfig | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Amplía la imagen estéreo por encima de bass_mono_hz manteniendo graves firmes."""
    cfg = config or StereoWidenerConfig()
    data, was_1d = _ensure_2d(audio)
    if not cfg.enabled or data.shape[1] < 2 or abs(cfg.width - 1.0) < 1e-4:
        return _restore_shape(data.copy(), was_1d)

    lp4, hp4, _ = _lr4_pair_and_allpass(cfg.bass_mono_hz, sample_rate)
    low = sosfilt(lp4, data, axis=0)
    high = sosfilt(hp4, data, axis=0)

    # Graves centrados (reduce diferencia L-R al 15 % para conservar pegada mono)
    low_mid = 0.5 * (low[:, 0] + low[:, 1])
    low_side = 0.5 * (low[:, 0] - low[:, 1]) * 0.15
    low_out = np.column_stack([low_mid + low_side, low_mid - low_side])

    # Medios/agudos con anchura controlada (con tope seguro de fase)
    width = float(np.clip(cfg.width, 0.5, 1.5))
    high_mid = 0.5 * (high[:, 0] + high[:, 1])
    high_side = 0.5 * (high[:, 0] - high[:, 1]) * width
    high_out = np.column_stack([high_mid + high_side, high_mid - high_side])

    return _restore_shape(low_out + high_out, was_1d)


# ---------------------------------------------------------------------------
# Etapa 6c: Soft Clipper x4 (redondeo musical de transitorios antes del limitador)
# ---------------------------------------------------------------------------
_OVERSAMPLE_CHUNK_SAMPLES = TARGET_SAMPLE_RATE * 30  # 30 s por bloque en etapas x4
_OVERSAMPLE_FIR_PAD = 256


def _soft_clip_block(
    block: np.ndarray,
    drive_lin: float,
    knee_lin: float,
    headroom: float,
    oversample: int,
) -> np.ndarray:
    up = resample_poly(block * drive_lin, up=oversample, down=1, axis=0)
    abs_up = np.abs(up)
    over = abs_up > knee_lin
    if np.any(over):
        excess = (abs_up[over] - knee_lin) / headroom
        shaped = knee_lin + headroom * np.tanh(excess)
        up[over] = np.sign(up[over]) * shaped

    down = resample_poly(up, up=1, down=oversample, axis=0)
    n_blk = block.shape[0]
    if down.shape[0] >= n_blk:
        return down[:n_blk]
    return np.pad(down, ((0, n_blk - down.shape[0]), (0, 0)))


def apply_soft_clipper(
    audio: np.ndarray,
    config: SoftClipperConfig | None = None,
    oversample: int = 4,
) -> np.ndarray:
    """Soft clipper con sobremuestreo x4 para controlar picos rápidos con calidez."""
    cfg = config or SoftClipperConfig()
    data, was_1d = _ensure_2d(audio)
    if not cfg.enabled or data.shape[0] == 0 or cfg.drive_db <= 0.0:
        return _restore_shape(data.copy(), was_1d)

    drive_lin = _db_to_lin(cfg.drive_db)
    ceiling_lin = _db_to_lin(cfg.ceiling_db)
    knee_lin = ceiling_lin * 0.72
    headroom = max(1e-6, ceiling_lin - knee_lin)
    n_samples = data.shape[0]

    if n_samples <= _OVERSAMPLE_CHUNK_SAMPLES:
        down = _soft_clip_block(data, drive_lin, knee_lin, headroom, oversample)
        return _restore_shape(down, was_1d)

    out = np.empty_like(data)
    for start in range(0, n_samples, _OVERSAMPLE_CHUNK_SAMPLES):
        end = min(n_samples, start + _OVERSAMPLE_CHUNK_SAMPLES)
        ext_start = max(0, start - _OVERSAMPLE_FIR_PAD)
        ext_end = min(n_samples, end + _OVERSAMPLE_FIR_PAD)
        block_out = _soft_clip_block(
            data[ext_start:ext_end], drive_lin, knee_lin, headroom, oversample
        )
        left_trim = start - ext_start
        out[start:end] = block_out[left_trim : left_trim + (end - start)]

    return _restore_shape(out, was_1d)


# ---------------------------------------------------------------------------
# Etapa 7: Limitador de pico verdadero (lookahead 5 ms, sobremuestreo x4)
# ---------------------------------------------------------------------------
def _limit_block_once(
    data_2d: np.ndarray,
    ceiling_dbtp: float,
    lookahead_ms: float,
    oversample: int,
    release_ms: float,
    sample_rate: int,
    valid_slice: tuple[int, int] | None = None,
) -> tuple[np.ndarray, float]:
    n_samples = data_2d.shape[0]
    if n_samples == 0:
        return data_2d.copy(), 0.0

    # 1. Sobremuestreo x4 (192 kHz) para detectar picos entre muestras
    up = resample_poly(data_2d, up=oversample, down=1, axis=0)
    up_len = up.shape[0]
    up_sr = sample_rate * oversample

    peak_4x = np.max(np.abs(up), axis=1)
    ceiling_lin = _db_to_lin(ceiling_dbtp)

    # Si ningún pico supera el techo, salir sin tocar la señal
    if float(np.max(peak_4x)) <= ceiling_lin:
        return data_2d.copy(), 0.0

    req_gain = np.minimum(1.0, ceiling_lin / np.maximum(peak_4x, 1e-12))
    del peak_4x

    # 2. Ventana de lookahead de 5 ms: sostiene la reducción antes y durante el transitorio
    lookahead_samples = max(4, int(round((lookahead_ms / 1000.0) * up_sr)))
    # Asegurar impar para centrado exacto alrededor del pico
    hold_size = lookahead_samples if (lookahead_samples % 2 == 1) else lookahead_samples + 1
    g_hold = minimum_filter1d(req_gain, size=hold_size, mode="nearest")

    # 3. Cola de release suave calculada en bloques de 1 ms (rápido y sin bombeo)
    hop_up = max(1, int(round(0.001 * up_sr)))
    n_frames = max(1, math.ceil(up_len / hop_up))
    pad = n_frames * hop_up - up_len
    if pad > 0:
        hold_frames = np.pad(g_hold, (0, pad), mode="edge").reshape(n_frames, hop_up).min(axis=1)
    else:
        hold_frames = g_hold.reshape(n_frames, hop_up).min(axis=1)

    dt_rel = hop_up / float(up_sr)
    alpha_rel = math.exp(-dt_rel / max(0.005, release_ms / 1000.0))
    rel_frames = np.empty(n_frames, dtype=np.float64)
    g_cur = float(hold_frames[0])
    for i in range(n_frames):
        val = float(hold_frames[i])
        if val < g_cur:
            g_cur = val
        else:
            g_cur = alpha_rel * g_cur + (1.0 - alpha_rel) * val
        rel_frames[i] = g_cur

    frame_centers = (np.arange(n_frames, dtype=np.float64) + 0.5) * hop_up
    g_rel = np.interp(np.arange(up_len, dtype=np.float64), frame_centers, rel_frames)
    g_env = np.minimum(g_hold, g_rel)
    del g_hold, g_rel

    # 4. Rampa suave de ataque (doble promedio móvil cuyo soporte total <= lookahead/2
    #    para que el pico quede siempre cubierto sin distorsión ni clics)
    smooth_win = max(3, lookahead_samples // 4)
    g_smooth = uniform_filter1d(g_env, size=smooth_win, mode="nearest")
    g_smooth = uniform_filter1d(g_smooth, size=smooth_win, mode="nearest")
    del g_env
    # Garantía estricta en picos extremos
    np.minimum(g_smooth, req_gain, out=g_smooth)
    del req_gain

    if valid_slice is not None:
        v0 = valid_slice[0] * oversample
        v1 = valid_slice[1] * oversample
        min_gain = max(float(np.min(g_smooth[v0:v1])), 1e-6)
    else:
        min_gain = max(float(np.min(g_smooth)), 1e-6)

    up *= g_smooth[:, np.newaxis]
    del g_smooth

    # 5. Bajar de 192 kHz a 48 kHz
    down = resample_poly(up, up=1, down=oversample, axis=0)
    del up
    if down.shape[0] >= n_samples:
        down = down[:n_samples]
    else:
        down = np.pad(down, ((0, n_samples - down.shape[0]), (0, 0)))

    max_red_db = -20.0 * math.log10(min_gain)
    return down, max_red_db


def _apply_true_peak_limiter_once(
    data_2d: np.ndarray,
    ceiling_dbtp: float,
    lookahead_ms: float,
    oversample: int,
    release_ms: float,
    sample_rate: int,
) -> tuple[np.ndarray, float]:
    n_samples = data_2d.shape[0]
    if n_samples == 0:
        return data_2d.copy(), 0.0

    chunk_samples = sample_rate * 30
    if n_samples <= chunk_samples:
        return _limit_block_once(
            data_2d=data_2d,
            ceiling_dbtp=ceiling_dbtp,
            lookahead_ms=lookahead_ms,
            oversample=oversample,
            release_ms=release_ms,
            sample_rate=sample_rate,
        )

    # Procesamiento por bloques con solapamiento amplio para archivos largos (hasta 1 hora)
    # sin disparar el uso de RAM en la etapa x4 (192 kHz).
    left_pad = max(
        sample_rate,
        int(round(((release_ms * 6.0) + (lookahead_ms * 2.0)) / 1000.0 * sample_rate))
        + _OVERSAMPLE_FIR_PAD,
    )
    right_pad = max(
        1024,
        int(round((lookahead_ms * 3.0) / 1000.0 * sample_rate)) + _OVERSAMPLE_FIR_PAD,
    )

    out = np.empty_like(data_2d)
    max_red_db = 0.0
    for start in range(0, n_samples, chunk_samples):
        end = min(n_samples, start + chunk_samples)
        ext_start = max(0, start - left_pad)
        ext_end = min(n_samples, end + right_pad)
        left_trim = start - ext_start
        valid_len = end - start
        block_out, block_red = _limit_block_once(
            data_2d=data_2d[ext_start:ext_end],
            ceiling_dbtp=ceiling_dbtp,
            lookahead_ms=lookahead_ms,
            oversample=oversample,
            release_ms=release_ms,
            sample_rate=sample_rate,
            valid_slice=(left_trim, left_trim + valid_len),
        )
        out[start:end] = block_out[left_trim : left_trim + valid_len]
        if block_red > max_red_db:
            max_red_db = block_red

    return out, max_red_db


def apply_true_peak_limiter(
    audio: np.ndarray,
    ceiling_dbtp: float = -1.5,
    config: LimiterConfig | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, float]:
    """Limitador de pico verdadero con lookahead 5 ms y sobremuestreo x4."""
    cfg = config or LimiterConfig()
    data, was_1d = _ensure_2d(audio)

    # Pequeño margen interno de 0.05 dB contra rizado del filtro de diezmado
    out, max_red = _apply_true_peak_limiter_once(
        data_2d=data,
        ceiling_dbtp=ceiling_dbtp - 0.05,
        lookahead_ms=cfg.lookahead_ms,
        oversample=cfg.oversample,
        release_ms=cfg.release_ms,
        sample_rate=sample_rate,
    )

    # Si tras bajar de 192 kHz a 48 kHz el pico verdadero aún roza el techo, dar una pasada de ajuste
    tp = measure_true_peak_dbtp(out, oversample=cfg.oversample)
    if tp > ceiling_dbtp:
        overshoot = tp - ceiling_dbtp + 0.08
        out, extra_red = _apply_true_peak_limiter_once(
            data_2d=out,
            ceiling_dbtp=ceiling_dbtp - overshoot,
            lookahead_ms=cfg.lookahead_ms,
            oversample=cfg.oversample,
            release_ms=cfg.release_ms,
            sample_rate=sample_rate,
        )
        max_red += extra_red

    return _restore_shape(out, was_1d), max_red


# ---------------------------------------------------------------------------
# Orquestador completo de la cadena DSP (Etapas 2 a 8)
# ---------------------------------------------------------------------------
def process_audio_chain(
    audio: np.ndarray,
    preset: Preset,
    sample_rate: int = TARGET_SAMPLE_RATE,
    codec_headroom_db: float = 0.0,
) -> tuple[np.ndarray, DSPDiagnostics]:
    """Ejecuta toda la cadena DSP en el orden exacto de la especificación.

    Args:
        audio: Array float32/float64 a 48 kHz (forma (N,) o (N, C)).
        preset: Preset cargado desde presets.json.
        sample_rate: Frecuencia de muestreo (48000 Hz por defecto).
        codec_headroom_db: Margen adicional bajo el techo dBTP para códecs con pérdida (ej. MP3).
    """
    data, was_1d = _ensure_2d(audio)

    # Etapa 1b: Declipper básico (repara mesetas recortadas si el original venía saturado)
    x, declipped_samples = apply_declipper(data, config=preset.declipper)

    # Etapa 2: Pasa-altos Butterworth 12 dB/oct a 30 Hz
    x = apply_highpass_butterworth(x, cutoff_hz=preset.highpass_hz, sample_rate=sample_rate)

    # Etapa 3: AGC lento (-18 LUFS corto plazo, ±6 dB o ±9 dB)
    x, agc_mean_gain_db = apply_slow_agc(x, config=preset.agc, sample_rate=sample_rate)
    post_agc_rms_db = compute_active_rms_db(x, sample_rate=sample_rate)

    # Etapa 4: Ecualización estándar (6 biquads + pasa-bajos 16 kHz opcional)
    x = apply_standard_eq(
        x,
        eq_config=preset.eq,
        lowpass_hz=preset.lowpass_hz,
        sample_rate=sample_rate,
    )

    # Etapa 5: Compresor multibanda de 5 bandas LR4 (umbrales relativos al nivel post-AGC)
    x, band_max_red = apply_multiband_compressor(
        x,
        config=preset.multiband,
        reference_rms_db=post_agc_rms_db,
        sample_rate=sample_rate,
    )

    # Etapa 6: De-esser suave 5–8 kHz
    x, deesser_max_red = apply_deesser(x, config=preset.deesser, sample_rate=sample_rate)

    # Etapa 6b: Expansor estéreo suave (graves centrados en mono)
    x = apply_stereo_widener(x, config=preset.stereo_widener, sample_rate=sample_rate)

    # Etapas 7 y 8: Normalización final en dos pasadas + soft clipper x4 + limitador true-peak x4
    effective_ceiling_db = preset.true_peak_dbtp - max(0.0, codec_headroom_db)
    metrics = measure_array(x, sample_rate=sample_rate)
    if not math.isfinite(metrics.integrated_lufs):
        raise ValueError("La señal procesada es silencio puro y no se puede normalizar.")

    total_linear_gain_db = 0.0
    total_limiter_red_db = 0.0

    # Pasada 1 (medición) -> Pasada 2 (ganancia lineal + soft clipper + limitador)
    # y ajuste fino en memoria si el limitador redujo la sonoridad integrada > 0.25 LU
    for iteration in range(4):
        delta_db = preset.target_lufs - metrics.integrated_lufs
        needs_gain = abs(delta_db) > 0.25
        needs_limit = metrics.true_peak_dbtp > effective_ceiling_db

        if not needs_gain and not needs_limit:
            break

        if needs_gain:
            x = x * _db_to_lin(delta_db)
            total_linear_gain_db += delta_db

        if iteration == 0 and preset.soft_clipper.enabled:
            clip_cfg = SoftClipperConfig(
                enabled=True,
                drive_db=preset.soft_clipper.drive_db,
                ceiling_db=min(preset.soft_clipper.ceiling_db, effective_ceiling_db),
            )
            x = apply_soft_clipper(x, config=clip_cfg, oversample=preset.limiter.oversample)

        # Si el pico verdadero supera el techo, actúa el limitador en vez de recortar
        tp_now = measure_true_peak_dbtp(x, oversample=preset.limiter.oversample)
        if tp_now > effective_ceiling_db:
            x, lim_red = apply_true_peak_limiter(
                x,
                ceiling_dbtp=effective_ceiling_db,
                config=preset.limiter,
                sample_rate=sample_rate,
            )
            total_limiter_red_db = max(total_limiter_red_db, lim_red)

        metrics = measure_array(x, sample_rate=sample_rate)

    # Garantía final absoluta de techo antes de entregar float32
    if metrics.true_peak_dbtp > effective_ceiling_db:
        x, lim_red = apply_true_peak_limiter(
            x,
            ceiling_dbtp=effective_ceiling_db,
            config=preset.limiter,
            sample_rate=sample_rate,
        )
        total_limiter_red_db = max(total_limiter_red_db, lim_red)
        metrics = measure_array(x, sample_rate=sample_rate)

    out_f32 = _restore_shape(x, was_1d).astype(np.float32)
    diag = DSPDiagnostics(
        declipped_samples=declipped_samples,
        agc_mean_gain_db=agc_mean_gain_db,
        post_agc_rms_db=post_agc_rms_db,
        band_max_reduction_db=band_max_red,
        deesser_max_reduction_db=deesser_max_red,
        limiter_max_reduction_db=total_limiter_red_db,
        final_linear_gain_db=total_linear_gain_db,
        final_metrics=metrics,
    )
    return out_f32, diag
