import numpy as np
from scipy.signal import welch
from scipy.stats import skew, kurtosis


def extract_time_features(window: np.ndarray):
    """
    Statistical features from time domain
    """
    return {
        'mean':     np.mean(window),
        'std':      np.std(window),
        'min':      np.min(window),
        'max':      np.max(window),
        'range':    np.max(window) - np.min(window),
        'skew':     skew(window),
        'kurtosis': kurtosis(window),
    }


def extract_freq_features(window: np.ndarray, fs: float = 64.0):
    """
    Frequency domain features using Welch method
    Dominant frequency = estimated heart rate frequency
    """
    freqs, psd = welch(window, fs=fs, nperseg=len(window)//2)

    # heart rate band: 0.5 - 4.0 Hz
    hr_band = (freqs >= 0.5) & (freqs <= 4.0)
    
    hr_freqs = freqs[hr_band]
    hr_psd   = psd[hr_band]

    dominant_freq = hr_freqs[np.argmax(hr_psd)] if len(hr_psd) > 0 else 0
    band_power    = np.sum(hr_psd)
    total_power   = np.sum(psd)
    power_ratio   = band_power / total_power if total_power > 0 else 0

    return {
        'dominant_freq':     dominant_freq,
        'dominant_freq_bpm': dominant_freq * 60,
        'hr_band_power':     band_power,
        'power_ratio':       power_ratio,
    }


def extract_window_features(bvp_window: np.ndarray, 
                             acc_window: np.ndarray, 
                             fs: float = 64.0):
    """
    Combine all features for one window
    """
    features = {}

    # BVP features
    bvp_time = extract_time_features(bvp_window)
    bvp_freq = extract_freq_features(bvp_window, fs)
    for k, v in bvp_time.items():
        features[f'bvp_{k}'] = v
    for k, v in bvp_freq.items():
        features[f'bvp_{k}'] = v

    # ACC features
    acc_time = extract_time_features(acc_window)
    for k, v in acc_time.items():
        features[f'acc_{k}'] = v

    return features


def build_feature_matrix(bvp_windows: np.ndarray, 
                          acc_windows: np.ndarray):
    """
    Build full feature matrix from all windows
    Returns numpy array ready for ML
    """
    import pandas as pd

    rows = []
    for i in range(len(bvp_windows)):
        feat = extract_window_features(bvp_windows[i], acc_windows[i])
        rows.append(feat)

    df = pd.DataFrame(rows)
    print(f"Feature matrix shape: {df.shape}")
    print(f"Features: {list(df.columns)}")
    return df