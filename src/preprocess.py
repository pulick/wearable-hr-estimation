import numpy as np
from scipy.signal import butter, filtfilt

def bandpass_filter(signal: np.ndarray, lowcut: float = 0.5, 
                    highcut: float = 4.0, fs: float = 64.0, order: int = 4):
    """
    Bandpass filter to remove noise from BVP signal
    Keep only heartbeat frequencies (0.5 - 4.0 Hz = 30 - 240 BPM)
    """
    nyq = fs / 2
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)


def compute_acc_magnitude(acc: np.ndarray):
    """
    Combine 3-axis ACC into single magnitude signal
    Removes direction dependency
    """
    return np.sqrt(np.sum(acc ** 2, axis=1))


def sliding_window(signal: np.ndarray, window_size: int, 
                   step_size: int):
    """
    Split signal into overlapping windows
    window_size: samples per window
    step_size: samples to slide forward
    """
    windows = []
    start = 0
    while start + window_size <= len(signal):
        windows.append(signal[start:start + window_size])
        start += step_size
    return np.array(windows)


def resample_signal(signal: np.ndarray, 
                    original_fs: int, target_fs: int):
    """
    Resample signal to target frequency
    Used to align ACC (32Hz) with BVP (64Hz)
    """
    from scipy.signal import resample
    target_length = int(len(signal) * target_fs / original_fs)
    return resample(signal, target_length)