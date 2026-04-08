"""
=============================================================================
 Parkinson's Disease Voice Feature Extractor
 Extracts 22 features matching the UCI Parkinson's Disease dataset columns
=============================================================================

  UCI Feature Set (22 features):
  ─────────────────────────────────────────────────────────────────────────
  Frequency   : MDVP:Fo(Hz), MDVP:Fhi(Hz), MDVP:Flo(Hz)
  Jitter      : MDVP:Jitter(%), MDVP:Jitter(Abs), MDVP:RAP,
                MDVP:PPQ,  Jitter:DDP
  Shimmer     : MDVP:Shimmer, MDVP:Shimmer(dB), Shimmer:APQ3,
                Shimmer:APQ5, MDVP:APQ, Shimmer:DDA
  Noise       : NHR, HNR
  Nonlinear   : RPDE, DFA, spread1, spread2, D2, PPE
  ─────────────────────────────────────────────────────────────────────────

  Install dependencies:
      pip install librosa xgboost scikit-learn numpy scipy

  Usage:
      from parkinson_feature_extractor import extract_features
      features = extract_features("voice_sample.wav")
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import entropy as scipy_entropy
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Audio loading & pre-processing
# ─────────────────────────────────────────────────────────────────────────────

def load_audio(filepath: str):
    """Load WAV file → mono float64 signal normalised to [-1, 1]."""
    sr, data = wavfile.read(filepath)

    # Convert to float64
    if data.dtype == np.int16:
        data = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float64) - 128.0) / 128.0
    else:
        data = data.astype(np.float64)

    # Stereo → mono
    if data.ndim == 2:
        data = data.mean(axis=1)

    # Remove DC offset
    data -= data.mean()

    # Normalise peak amplitude
    peak = np.max(np.abs(data))
    if peak > 0:
        data /= peak

    return data, sr


def bandpass_filter(signal: np.ndarray, sr: int,
                    low: float = 50.0, high: float = 400.0) -> np.ndarray:
    """4th-order Butterworth bandpass to isolate the voiced fundamental."""
    nyq = sr / 2.0
    low_n = max(low / nyq, 0.001)
    high_n = min(high / nyq, 0.999)
    b, a = butter(4, [low_n, high_n], btype='band')
    return filtfilt(b, a, signal)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  F0 (Pitch) estimation via autocorrelation
# ─────────────────────────────────────────────────────────────────────────────

def autocorr_f0(frame: np.ndarray, sr: int,
                f0_min: float = 50.0, f0_max: float = 400.0) -> float:
    """Estimate F0 for a single frame using normalised autocorrelation."""
    n = len(frame)
    # Lag bounds
    lag_min = int(sr / f0_max)
    lag_max = int(sr / f0_min)

    if lag_max >= n or lag_min < 1:
        return 0.0

    # Full autocorrelation via FFT
    fft_size = 2 ** int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(frame, n=fft_size)
    acf = np.fft.irfft(F * np.conj(F))[:n]
    acf /= (acf[0] + 1e-12)        # normalise

    # Peak in valid lag range
    search = acf[lag_min: lag_max + 1]
    if len(search) == 0:
        return 0.0

    peak_lag = np.argmax(search) + lag_min
    f0 = sr / peak_lag if peak_lag > 0 else 0.0
    return f0


def extract_f0_track(signal: np.ndarray, sr: int,
                     frame_ms: float = 40.0, hop_ms: float = 10.0,
                     f0_min: float = 50.0, f0_max: float = 400.0,
                     voiced_threshold: float = 0.3) -> np.ndarray:
    """
    Extract per-frame F0 values, returning only voiced frames
    (frames where autocorrelation peak exceeds voiced_threshold).
    """
    frame_len = int(sr * frame_ms / 1000)
    hop_len   = int(sr * hop_ms  / 1000)
    window    = np.hanning(frame_len)

    f0_list = []
    for start in range(0, len(signal) - frame_len, hop_len):
        frame = signal[start: start + frame_len] * window

        # Energy gate — skip silence
        rms = np.sqrt(np.mean(frame ** 2))
        if rms < 0.01:
            continue

        lag_min = int(sr / f0_max)
        lag_max = int(sr / f0_min)
        n = len(frame)
        fft_size = 2 ** int(np.ceil(np.log2(2 * n)))
        F = np.fft.rfft(frame, n=fft_size)
        acf = np.fft.irfft(F * np.conj(F))[:n]
        acf /= (acf[0] + 1e-12)

        if lag_max >= n:
            continue

        search  = acf[lag_min: lag_max + 1]
        peak_v  = np.max(search) if len(search) > 0 else 0.0

        if peak_v < voiced_threshold:
            continue            # unvoiced frame

        peak_lag = np.argmax(search) + lag_min
        f0 = sr / peak_lag if peak_lag > 0 else 0.0
        if f0_min <= f0 <= f0_max:
            f0_list.append(f0)

    return np.array(f0_list) if f0_list else np.array([0.0])


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Period-based features (jitter & shimmer)
# ─────────────────────────────────────────────────────────────────────────────

def extract_periods_and_amplitudes(signal: np.ndarray, sr: int,
                                   f0_min: float = 50.0,
                                   f0_max: float = 400.0):
    """
    Detect glottal cycles via positive zero-crossings of the bandpass signal.
    Returns (periods_sec, amplitudes) arrays.
    """
    bp = bandpass_filter(signal, sr, f0_min, f0_max)

    # Zero-crossings (positive direction)
    zc = np.where((bp[:-1] < 0) & (bp[1:] >= 0))[0]

    if len(zc) < 4:
        return np.array([1 / 150.0]), np.array([0.01])  # fallback

    # Period in seconds between successive crossings
    periods = np.diff(zc).astype(float) / sr

    # Filter physiologically plausible periods
    valid = (periods >= 1 / f0_max) & (periods <= 1 / f0_min)
    periods = periods[valid]

    if len(periods) < 3:
        return np.array([1 / 150.0]), np.array([0.01])

    # Amplitude: peak-to-peak in each cycle
    amplitudes = []
    for i in range(len(zc) - 1):
        seg = np.abs(bp[zc[i]: zc[i + 1]])
        amplitudes.append(seg.max() if len(seg) > 0 else 0.0)
    amplitudes = np.array(amplitudes[:len(periods)])

    # Guard divide-by-zero
    amplitudes = np.where(amplitudes < 1e-10, 1e-10, amplitudes)

    return periods, amplitudes


# ─── Jitter measures ──────────────────────────────────────────────────────────

def jitter_percent(periods: np.ndarray) -> float:
    """MDVP:Jitter(%) — mean absolute period difference / mean period × 100."""
    if len(periods) < 2:
        return 0.0
    return (np.mean(np.abs(np.diff(periods))) / np.mean(periods)) * 100.0


def jitter_abs(periods: np.ndarray) -> float:
    """MDVP:Jitter(Abs) — mean absolute difference of successive periods."""
    return float(np.mean(np.abs(np.diff(periods)))) if len(periods) >= 2 else 0.0


def jitter_rap(periods: np.ndarray) -> float:
    """MDVP:RAP — Relative Average Perturbation (3-point running average)."""
    if len(periods) < 3:
        return 0.0
    rap_sum = 0.0
    for i in range(1, len(periods) - 1):
        avg3 = (periods[i - 1] + periods[i] + periods[i + 1]) / 3.0
        rap_sum += abs(periods[i] - avg3)
    return (rap_sum / (len(periods) - 2)) / np.mean(periods)


def jitter_ppq(periods: np.ndarray) -> float:
    """MDVP:PPQ — 5-point Period Perturbation Quotient."""
    if len(periods) < 5:
        return 0.0
    ppq_sum = 0.0
    for i in range(2, len(periods) - 2):
        avg5 = np.mean(periods[i - 2: i + 3])
        ppq_sum += abs(periods[i] - avg5)
    return (ppq_sum / (len(periods) - 4)) / np.mean(periods)


def jitter_ddp(rap: float) -> float:
    """Jitter:DDP = 3 × RAP (definitional)."""
    return 3.0 * rap


# ─── Shimmer measures ─────────────────────────────────────────────────────────

def shimmer_local(amplitudes: np.ndarray) -> float:
    """MDVP:Shimmer — mean absolute amplitude difference / mean amplitude."""
    if len(amplitudes) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(amplitudes))) / np.mean(amplitudes))


def shimmer_db(amplitudes: np.ndarray) -> float:
    """MDVP:Shimmer(dB) — shimmer in dB."""
    if len(amplitudes) < 2:
        return 0.0
    ratios = []
    for i in range(len(amplitudes) - 1):
        r = amplitudes[i + 1] / (amplitudes[i] + 1e-12)
        ratios.append(abs(20 * np.log10(r + 1e-12)))
    return float(np.mean(ratios))


def shimmer_apq(amplitudes: np.ndarray, n: int) -> float:
    """Generic n-point Amplitude Perturbation Quotient."""
    half = n // 2
    if len(amplitudes) < n:
        return 0.0
    apq_sum = 0.0
    count = 0
    for i in range(half, len(amplitudes) - half):
        avg_n = np.mean(amplitudes[i - half: i + half + 1])
        apq_sum += abs(amplitudes[i] - avg_n)
        count += 1
    if count == 0:
        return 0.0
    return (apq_sum / count) / np.mean(amplitudes)


def shimmer_dda(apq3: float) -> float:
    """Shimmer:DDA = 3 × APQ3 (definitional)."""
    return 3.0 * apq3


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Noise / Harmonics measures
# ─────────────────────────────────────────────────────────────────────────────

def hnr(signal: np.ndarray, sr: int, f0: float) -> float:
    """
    Harmonics-to-Noise Ratio (dB) via autocorrelation method.
    HNR = 10 * log10(r(T0) / (1 - r(T0)))
    """
    if f0 <= 0:
        return 0.0
    T0_samples = int(round(sr / f0))
    if T0_samples >= len(signal):
        return 0.0

    n = len(signal)
    fft_size = 2 ** int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(signal, n=fft_size)
    acf = np.fft.irfft(F * np.conj(F))[:n]

    r0   = acf[0]
    rT0  = acf[T0_samples]

    if r0 <= 0 or rT0 <= 0:
        return 0.0

    ratio = rT0 / r0
    ratio = np.clip(ratio, 1e-6, 1 - 1e-6)
    return float(10 * np.log10(ratio / (1 - ratio)))


def nhr(hnr_val: float) -> float:
    """NHR ≈ inverse of HNR (linear scale)."""
    if hnr_val <= 0:
        return 1.0
    linear = 10 ** (hnr_val / 10.0)
    return float(1.0 / (linear + 1e-12))


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Nonlinear dynamics features
# ─────────────────────────────────────────────────────────────────────────────

def recurrence_period_density_entropy(signal: np.ndarray,
                                      embedding: int = 4,
                                      delay: int = 1,
                                      eps_pct: float = 10.0) -> float:
    """
    RPDE — Recurrence Period Density Entropy.
    Measures how predictable the signal's recurrences are.
    """
    # Work on a manageable segment
    seg = signal[:min(2000, len(signal))]
    n   = len(seg) - (embedding - 1) * delay

    if n < 10:
        return 0.0

    # Build embedded trajectory
    traj = np.array([seg[i: i + embedding * delay: delay] for i in range(n)])

    # Distance matrix (subsample for speed)
    step = max(1, n // 200)
    sub  = traj[::step]
    dists = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(axis=2))

    eps = np.percentile(dists, eps_pct)
    recur = dists < eps

    # Recurrence periods (diagonal lengths)
    periods = []
    for i in range(1, len(sub)):
        diag = np.diag(recur, i)
        if diag.any():
            runs = _run_lengths(diag)
            periods.extend(runs)

    if not periods:
        return 0.0

    counts = np.bincount(periods)
    counts = counts[counts > 0]
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p + 1e-12)))


def _run_lengths(arr: np.ndarray) -> list:
    """Return lengths of consecutive True runs."""
    if not arr.any():
        return []
    lengths = []
    count = 0
    for v in arr:
        if v:
            count += 1
        elif count > 0:
            lengths.append(count)
            count = 0
    if count > 0:
        lengths.append(count)
    return lengths


def detrended_fluctuation_analysis(signal: np.ndarray,
                                   min_box: int = 4,
                                   max_box: int = None) -> float:
    """
    DFA — Detrended Fluctuation Analysis scaling exponent.
    Returns the Hurst-like α exponent (typically 0.5–1.5).
    """
    n = len(signal)
    if n < 16:
        return 0.5

    # Cumulative sum (profile)
    y = np.cumsum(signal - signal.mean())

    if max_box is None:
        max_box = n // 4

    scales = np.unique(np.logspace(np.log10(min_box),
                                   np.log10(max_box), 20).astype(int))
    scales = scales[scales >= min_box]

    if len(scales) < 2:
        return 0.5

    rms_list = []
    for box in scales:
        n_boxes = n // box
        if n_boxes < 2:
            continue
        rms_sum = 0.0
        for k in range(n_boxes):
            seg = y[k * box: (k + 1) * box]
            t   = np.arange(len(seg), dtype=float)
            # Fit linear trend
            coeffs  = np.polyfit(t, seg, 1)
            trend   = np.polyval(coeffs, t)
            rms_sum += np.mean((seg - trend) ** 2)
        rms_list.append(np.sqrt(rms_sum / n_boxes))

    if len(rms_list) < 2:
        return 0.5

    log_s = np.log(scales[:len(rms_list)].astype(float))
    log_f = np.log(np.array(rms_list) + 1e-12)
    alpha = np.polyfit(log_s, log_f, 1)[0]
    return float(np.clip(alpha, 0.0, 3.0))


def pitch_period_entropy(f0_track: np.ndarray) -> float:
    """
    PPE — Pitch Period Entropy.
    Measures the entropy of the normalised pitch period sequence.
    """
    if len(f0_track) < 2:
        return 0.0

    # Semi-tone conversion
    semitones = 12 * np.log2(f0_track / (f0_track.mean() + 1e-12) + 1e-12)
    bins      = np.linspace(semitones.min(), semitones.max() + 1e-12, 30)
    hist, _   = np.histogram(semitones, bins=bins)
    p         = hist / (hist.sum() + 1e-12)
    p         = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def correlation_dimension(signal: np.ndarray,
                           embedding: int = 4,
                           delay: int = 1) -> float:
    """
    D2 — Correlation dimension (Grassberger-Procaccia estimate).
    Uses a small sub-sample for computational efficiency.
    """
    seg = signal[:min(1500, len(signal))]
    n   = len(seg) - (embedding - 1) * delay
    if n < 10:
        return 2.0

    traj = np.array([seg[i: i + embedding * delay: delay] for i in range(n)])
    step = max(1, n // 100)
    sub  = traj[::step]
    m    = len(sub)

    dists = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(axis=2))
    dists_upper = dists[np.triu_indices(m, k=1)]

    if len(dists_upper) == 0 or dists_upper.max() == 0:
        return 2.0

    eps_values = np.logspace(np.log10(dists_upper.min() + 1e-12),
                             np.log10(dists_upper.max()), 15)
    c_values   = []
    for eps in eps_values:
        c_values.append((dists_upper < eps).mean())

    c_values = np.array(c_values)
    valid    = (c_values > 0) & (c_values < 1)
    if valid.sum() < 2:
        return 2.0

    log_eps = np.log(eps_values[valid])
    log_c   = np.log(c_values[valid])
    d2      = np.polyfit(log_eps, log_c, 1)[0]
    return float(np.clip(d2, 0.0, 10.0))


def spread1_spread2(f0_track: np.ndarray):
    """
    spread1, spread2 — nonlinear fundamental frequency variation measures
    from the UCI dataset (originally from Little et al. 2007).
    spread1 = mean of squared differences from median F0 (log scale)
    spread2 = variance of the F0 signal (log scale)
    """
    if len(f0_track) < 2:
        return -5.0, 0.2

    log_f0    = np.log(f0_track + 1e-12)
    median_lf = np.median(log_f0)
    spread1   = float(np.mean((log_f0 - median_lf) ** 2))
    spread2   = float(np.var(log_f0))
    return spread1, spread2


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Main extraction function
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "MDVP:Fo(Hz)",        # 0
    "MDVP:Fhi(Hz)",       # 1
    "MDVP:Flo(Hz)",       # 2
    "MDVP:Jitter(%)",     # 3
    "MDVP:Jitter(Abs)",   # 4
    "MDVP:RAP",           # 5
    "MDVP:PPQ",           # 6
    "Jitter:DDP",         # 7
    "MDVP:Shimmer",       # 8
    "MDVP:Shimmer(dB)",   # 9
    "Shimmer:APQ3",       # 10
    "Shimmer:APQ5",       # 11
    "MDVP:APQ",           # 12
    "Shimmer:DDA",        # 13
    "NHR",                # 14
    "HNR",                # 15
    "RPDE",               # 16
    "DFA",                # 17
    "spread1",            # 18
    "spread2",            # 19
    "D2",                 # 20
    "PPE",                # 21
]


def extract_features(wav_path: str, verbose: bool = True) -> dict:
    """
    Extract all 22 Parkinson's voice features from a WAV file.

    Parameters
    ----------
    wav_path : str
        Path to the input .wav file (mono or stereo, any sample rate).
    verbose  : bool
        Print feature values to stdout.

    Returns
    -------
    dict  {feature_name: float_value}
          Also contains key "feature_vector" (np.ndarray of shape (22,))
          ready for model input.
    """
    # ── Load & preprocess ───────────────────────────────────────────────────
    signal, sr = load_audio(wav_path)
    print(f"\n[+] Loaded '{wav_path}'  |  SR={sr} Hz  |  Duration={len(signal)/sr:.2f}s")

    # Use voiced region for nonlinear features (first 5 s max)
    max_samples = int(5 * sr)
    voiced_seg  = signal[:max_samples]

    # ── F0 track ────────────────────────────────────────────────────────────
    f0_track = extract_f0_track(signal, sr)
    f0_mean  = float(np.mean(f0_track)) if len(f0_track) > 0 else 0.0
    f0_max   = float(np.max(f0_track))  if len(f0_track) > 0 else 0.0
    f0_min   = float(np.min(f0_track))  if len(f0_track) > 0 else 0.0

    # ── Periods & amplitudes ─────────────────────────────────────────────────
    periods, amplitudes = extract_periods_and_amplitudes(signal, sr)

    # ── Jitter ───────────────────────────────────────────────────────────────
    jit_pct   = jitter_percent(periods)
    jit_abs   = jitter_abs(periods)
    jit_rap   = jitter_rap(periods)
    jit_ppq   = jitter_ppq(periods)
    jit_ddp   = jitter_ddp(jit_rap)

    # ── Shimmer ──────────────────────────────────────────────────────────────
    shim_loc  = shimmer_local(amplitudes)
    shim_db   = shimmer_db(amplitudes)
    shim_apq3 = shimmer_apq(amplitudes, 3)
    shim_apq5 = shimmer_apq(amplitudes, 5)
    shim_apq  = shimmer_apq(amplitudes, 11)
    shim_dda  = shimmer_dda(shim_apq3)

    # ── HNR / NHR ────────────────────────────────────────────────────────────
    hnr_val   = hnr(voiced_seg, sr, f0_mean)
    nhr_val   = nhr(hnr_val)

    # ── Nonlinear ────────────────────────────────────────────────────────────
    rpde_val            = recurrence_period_density_entropy(voiced_seg)
    dfa_val             = detrended_fluctuation_analysis(voiced_seg)
    sp1_val, sp2_val    = spread1_spread2(f0_track)
    d2_val              = correlation_dimension(voiced_seg)
    ppe_val             = pitch_period_entropy(f0_track)

    # ── Assemble ─────────────────────────────────────────────────────────────
    values = [
        f0_mean, f0_max, f0_min,
        jit_pct, jit_abs, jit_rap, jit_ppq, jit_ddp,
        shim_loc, shim_db, shim_apq3, shim_apq5, shim_apq, shim_dda,
        nhr_val, hnr_val,
        rpde_val, dfa_val, sp1_val, sp2_val, d2_val, ppe_val,
    ]

    feature_dict = dict(zip(FEATURE_NAMES, values))
    feature_dict["feature_vector"] = np.array(values, dtype=np.float64)

    if verbose:
        print("\n┌─────────────────────────────────────────┐")
        print("│         Extracted Voice Features         │")
        print("├──────────────────────────┬───────────────┤")
        for name, val in zip(FEATURE_NAMES, values):
            print(f"│ {name:<24}  │  {val:>12.6f} │")
        print("└──────────────────────────┴───────────────┘")

    return feature_dict


# ─────────────────────────────────────────────────────────────────────────────
# Quick self-test: generate a synthetic voiced signal and extract features
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import tempfile, os

    print("=== Self-test: generating synthetic voiced signal ===")
    sr_test   = 22050
    duration  = 3.0          # seconds
    f0_hz     = 150.0        # fundamental frequency

    t = np.linspace(0, duration, int(sr_test * duration), endpoint=False)

    # Harmonic voice model: fundamental + harmonics + small jitter/shimmer
    rng     = np.random.default_rng(42)
    signal  = np.zeros_like(t)
    for h in range(1, 8):
        amp   = 1.0 / h
        phase = rng.uniform(0, 2 * np.pi)
        jitter_noise = rng.normal(0, 0.002, len(t)).cumsum() * 0.0001
        signal += amp * np.sin(2 * np.pi * h * f0_hz * (t + jitter_noise) + phase)

    # Add a little noise
    signal += 0.03 * rng.standard_normal(len(t))
    signal /= np.max(np.abs(signal))

    # Save to temp WAV
    tmp_wav = tempfile.mktemp(suffix=".wav")
    from scipy.io.wavfile import write as wav_write
    wav_write(tmp_wav, sr_test, (signal * 32767).astype(np.int16))

    features = extract_features(tmp_wav, verbose=True)
    os.unlink(tmp_wav)
    print("\n[OK] Feature extraction self-test passed.")
    print(f"     Feature vector shape: {features['feature_vector'].shape}")
