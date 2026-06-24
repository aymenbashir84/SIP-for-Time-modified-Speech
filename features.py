"""
features.py
===========
Feature extraction functions for the SIP pipeline:

  - Log-mel spectrogram computation (via si_utils)
  - STM (Spectro-Temporal Modulation) filter bank for STGI / eSTOI
  - wSTMI filter bank
  - MFCC-based DTW path computation (alternative alignment strategy)
"""

import numpy as np
import librosa
import linmdtw

from si_utils import log_mel_spectrogram, sgbfb


def get_segments_dtw(X, Y, R, Fs):
    """
    Apply the Spectro-Temporal Modulation (STM) filter bank to pre-computed
    log-mel spectrograms.

    Parameters
    ----------
    X : np.ndarray
        Log-mel spectrogram of the clean (unmodified) reference signal.
    Y : np.ndarray
        Log-mel spectrogram of the degraded signal.
    R : np.ndarray
        Log-mel spectrogram of the clean modified (processed) reference.
    Fs : int or float
        Sampling frequency (informational only; processing targets 10 000 Hz).

    Returns
    -------
    X_hat, Y_hat, R_hat : np.ndarray
        STM feature tensors of shape (11, 4, num_bands, num_frames).
    """
    # 11 spectral x 4 temporal modulation channels
    STM_channels = np.ones((11, 4))

    X_hat = np.array(sgbfb(X, STM_channels))
    Y_hat = np.array(sgbfb(Y, STM_channels))
    R_hat = np.array(sgbfb(R, STM_channels))

    return X_hat, Y_hat, R_hat


def get_segments_wstmi_dtw(X, Y, R, fs):
    """
    Apply the wSTMI spectro-temporal filter bank to pre-computed log-mel
    spectrograms.

    Parameters
    ----------
    X : np.ndarray
        Log-mel spectrogram of the clean reference.
    Y : np.ndarray
        Log-mel spectrogram of the degraded signal.
    R : np.ndarray
        Log-mel spectrogram of the clean modified reference.
    fs : int or float
        Sampling frequency (informational).

    Returns
    -------
    X, Y, R : np.ndarray
        wSTMI feature tensors.
    """
    # Spectral and temporal modulation frequencies from Edraki et al.
    omega_s = np.array([0.081, 0.128, 0.326, 0.518])
    omega_t = np.array([0, 0.389, 0.619])

    X = sgbfb(X, omega_s=omega_s, omega_t=omega_t)
    Y = sgbfb(Y, omega_s=omega_s, omega_t=omega_t)
    R = sgbfb(R, omega_s=omega_s, omega_t=omega_t)

    return X, Y, R


def get_paths_mfcc(X, Y, R, Fs):
    """
    Compute DTW alignment paths using MFCC features.

    Parameters
    ----------
    X : np.ndarray
        Log-mel spectrogram of the clean reference.
    Y : np.ndarray
        Log-mel spectrogram of the degraded signal.
    R : np.ndarray
        Log-mel spectrogram of the clean modified reference.
    Fs : int or float
        Sampling frequency.

    Returns
    -------
    list of [np.ndarray, np.ndarray]
        [path_clean_vs_ref, path_clean_vs_degraded]
    """
    fmax = min(np.floor(10000 / 2), 12000)
    mfccs_x = librosa.feature.mfcc(S=X, n_mfcc=15, fmin=64, fmax=fmax)
    mfccs_y = librosa.feature.mfcc(S=Y, n_mfcc=15, fmin=64, fmax=fmax)
    mfccs_r = librosa.feature.mfcc(S=R, n_mfcc=15, fmin=64, fmax=fmax)

    _, pathcc_c = linmdtw.linmdtw(mfccs_x.T, mfccs_r.T, do_gpu=False)
    _, pathcc_d = linmdtw.linmdtw(mfccs_x.T, mfccs_y.T, do_gpu=False)

    return [pathcc_c, pathcc_d]
