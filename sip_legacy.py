"""
sip_legacy.py
============
Speech Intelligibility Prediction (SIP) pipeline for the HurryII dataset.

This module implements a DTW-aligned speech intelligibility evaluation framework.
Given clean and degraded speech pairs, it:
  1. Optionally removes silent frames (via energy-based VAD or an external mask).
  2. Computes log-mel spectrograms and spectro-temporal modulation (STM) features.
  3. Aligns signals using Dynamic Time Warping (DTW) on STM feature vectors.
  4. Computes intelligibility scores with multiple metrics:
       - STGI  (Spectro-Temporal Glimpse Index, standard and mean-frame variants)                                                               
       - wSTMI (weighted Spectro-Temporal Modulation Index, standard and mean-frame variants)
       - STOI / eSTOI (Short-Time Objective Intelligibility, standard and extended)

External dependencies (not in stdlib / pip):
  - linmdtw        : GPU-accelerated linear-memory DTW
  - si_utils       : project-local module providing log_mel_spectrogram, sgbfb,
                     remove_silent_frames, remove_silent_frames_idx,
                     bug_remove_silent_frames
  - utils          : project-local module providing thirdoct, stft, resample_oct, EPS
"""

# =============================================================================
# Standard library imports
# =============================================================================
import os
import glob
import time
import warnings
from collections import defaultdict

# =============================================================================
# Third-party imports
# =============================================================================
import numpy as np
import scipy
import scipy.io
from scipy.io import loadmat, savemat
from scipy.signal import resample_poly
from scipy.signal.windows import hann
import matplotlib.pyplot as plt
import soundfile as sf
import librosa
import linmdtw

# =============================================================================
# Project-local imports
# =============================================================================
from si_utils import (
    log_mel_spectrogram,
    remove_silent_frames,
    remove_silent_frames_idx,
    sgbfb,
    bug_remove_silent_frames,
)
import utils

warnings.filterwarnings("ignore")

# =============================================================================
# Global constants
# =============================================================================
FS = 10000        # Target sampling frequency (Hz)
N_FRAME = 256     # Frame length for VAD / STFT windowing
NFFT = 512        # FFT size for STOI/eSTOI computation
NUMBAND = 15      # Number of 1/3-octave bands
MINFREQ = 150     # Centre frequency of lowest 1/3-octave band (Hz)
N_STOI = 30       # Short-time segment length (frames) for STOI
BETA = -15.0      # Lower SDR bound for STOI clipping
DYN_RANGE = 40    # Dynamic range threshold for silence removal (dB)
EPS = np.finfo("float").eps

# Precompute 1/3-octave band matrix and its centre frequencies (used by STOI)
OBM, CF = utils.thirdoct(FS, NFFT, NUMBAND, MINFREQ)

# =============================================================================
# Section 1: Utility / helper functions
# =============================================================================

def create_mask(arr):
    """
    Build a binary mask array that has 1s at positions listed in arr and 0s
    everywhere else (including gaps between consecutive elements).

    Parameters
    ----------
    arr : list of int
        Sorted list of 1-positions (unique frame indices).

    Returns
    -------
    list of int
        Binary mask whose length reaches the last element of arr.
    """
    if not arr:
        return []

    mask = [0] * arr[0]
    mask.append(1)

    for i in range(1, len(arr)):
        gap = arr[i] - arr[i - 1] - 1
        mask.extend([0] * gap)
        mask.append(1)

    return mask


def transform_array(arr, return_mapping=False):
    """
    Re-index an integer array so that its unique values are mapped to
    consecutive integers starting from 0 (preserving order of first occurrence).

    Parameters
    ----------
    arr : array-like of int
        Input index array (e.g. DTW path column).
    return_mapping : bool, optional
        If True, also return the {original -> new} mapping dict.

    Returns
    -------
    new_arr : list of int
        Re-indexed array.
    mapping : dict (only if return_mapping=True)
        Maps original values to their new consecutive indices.
    """
    mapping = {}
    new_arr = []
    current_count = 0

    for num in arr:
        if num not in mapping:
            mapping[int(num)] = current_count
            current_count += 1
        new_arr.append(mapping[num])

    if return_mapping:
        return new_arr, mapping
    return new_arr


def keep_zeros_edges_list(seq):
    """
    Force leading and trailing 0s in a binary mask to remain 0, converting
    only the interior zeros (between the first and last 1) to 1.

    Parameters
    ----------
    seq : np.ndarray
        1-D binary array (0 = silence, 1 = speech).

    Returns
    -------
    np.ndarray
        Modified mask with interior filled to 1 between the outermost 1s.
    """
    ones = np.where(seq == 1)
    min_idx = np.min(ones)
    max_idx = np.max(ones)
    seq = np.hstack([
        np.zeros(min_idx),
        np.ones(max_idx - min_idx + 1),
        np.zeros(len(seq) - max_idx - 1),
    ])
    return seq


def fill_short_silences(mask, threshold):
    """
    Convert short silent segments (shorter than threshold frames) to speech
    in a binary mask.

    Parameters
    ----------
    mask : array-like
        Binary sequence (0 = silence, 1 = speech).
    threshold : int
        Silent segments with fewer than threshold frames are filled with 1.

    Returns
    -------
    np.ndarray
        Modified mask with short silences filled in.
    """
    mask = np.array(mask, dtype=int)
    modified = mask.copy()

    diffs = np.diff(np.concatenate(([1], mask, [1])))
    starts = np.where(diffs == -1)[0]   # silence start
    ends = np.where(diffs == 1)[0]      # silence end

    for s, e in zip(starts, ends):
        if (e - s) <= threshold:
            modified[s:e] = 1

    return modified


def vect_two_norm(x, axis=-1):
    """
    Compute the squared L2 norm along axis for an array of vectors.
    """
    return np.sum(np.square(x), axis=axis, keepdims=True)


def row_col_normalize(x):
    """
    Apply row-then-column mean-and-variance normalisation to a 3-D array
    of 2-D segments (as required by eSTOI).

    Parameters
    ----------
    x : np.ndarray, shape (num_segments, num_bands, segment_len)

    Returns
    -------
    x_normed : np.ndarray, same shape as x
    """
    # Row normalisation (along last axis)
    x_normed = x + EPS * np.random.standard_normal(x.shape)
    x_normed -= np.mean(x_normed, axis=-1, keepdims=True)
    x_normed += EPS * np.random.standard_normal(x_normed.shape)
    x_inv = 1.0 / np.sqrt(vect_two_norm(x_normed))
    x_diags = np.array([np.diag(x_inv[i].reshape(-1)) for i in range(x_inv.shape[0])])
    x_normed = np.matmul(x_diags, x_normed)

    # Column normalisation (along second-to-last axis)
    x_normed += EPS * np.random.standard_normal(x_normed.shape)
    x_normed -= np.mean(x_normed, axis=1, keepdims=True)
    x_normed += EPS * np.random.standard_normal(x_normed.shape)
    x_inv = 1.0 / np.sqrt(vect_two_norm(x_normed, axis=1))
    x_diags = np.array([np.diag(x_inv[i].reshape(-1)) for i in range(x_inv.shape[0])])
    x_normed = np.matmul(x_normed, x_diags)

    return x_normed


# =============================================================================
# Section 2: DTW repeated-frame index helpers
# =============================================================================

def repeated_indices(path):
    """
    Find groups of path entries that repeat the same frame index in either
    the X (column 0) or Y (column 1) dimension.

    Parameters
    ----------
    path : np.ndarray, shape (L, 2)
        DTW alignment path as an array of (x_index, y_index) pairs.

    Returns
    -------
    repeated_indices0 : list of list of int
        Groups of path-entry indices that map to the same frame.
    indices_to_exclude : set of int
        Path-entry indices to drop (all but the first in each group).
    """
    arr0 = path[:, 0]
    arr1 = path[:, 1]

    value_to_indices0 = defaultdict(list)
    value_to_indices1 = defaultdict(list)

    for idx, val in enumerate(arr0):
        value_to_indices0[val].append(idx)
    for idx, val in enumerate(arr1):
        value_to_indices1[val].append(idx)

    repeated_indices0 = [g for g in value_to_indices0.values() if len(g) > 1]
    repeated_indices1 = [g for g in value_to_indices1.values() if len(g) > 1]

    for r_i in repeated_indices1:
        if r_i not in repeated_indices0:
            repeated_indices0.append(r_i)

    indices_to_exclude = set()
    for group in repeated_indices0:
        indices_to_exclude.update(group[1:])

    return repeated_indices0, indices_to_exclude


def repeated_indicesx(path):
    """
    Find repeated frame indices along the X axis (column 0) of the DTW path.

    Parameters
    ----------
    path : np.ndarray, shape (L, 2)

    Returns
    -------
    repeated_indices0 : list of list of int
    indices_to_exclude : set of int
    """
    arr0 = path[:, 0]
    value_to_indices0 = defaultdict(list)

    for idx, val in enumerate(arr0):
        value_to_indices0[val].append(idx)

    repeated_indices0 = [g for g in value_to_indices0.values() if len(g) > 1]
    indices_to_exclude = set()
    for group in repeated_indices0:
        indices_to_exclude.update(group[1:])

    return repeated_indices0, indices_to_exclude


def repeated_indicesy(path):
    """
    Find repeated frame indices along the Y axis (column 1) of the DTW path.

    Parameters
    ----------
    path : np.ndarray, shape (L, 2)

    Returns
    -------
    repeated_indices1 : list of list of int
    indices_to_exclude : set of int
    """
    arr1 = path[:, 1]
    value_to_indices1 = defaultdict(list)

    for idx, val in enumerate(arr1):
        value_to_indices1[val].append(idx)

    repeated_indices1 = [g for g in value_to_indices1.values() if len(g) > 1]
    indices_to_exclude = set()
    for group in repeated_indices1:
        indices_to_exclude.update(group[1:])

    return repeated_indices1, indices_to_exclude


def reconstruct_corrn(corr):
    """
    Collapse a 3-D segment array back to a 2-D correlation matrix.

    Concatenates the first full segment with only the last column of each
    subsequent segment.

    Parameters
    ----------
    corr : np.ndarray, shape (num_segments, n, m)

    Returns
    -------
    corrn : np.ndarray, shape (n, num_segments + m - 1)
    """
    num_segments, n, m = corr.shape
    parts = [corr[0, :, :]]
    for i in range(1, num_segments):
        parts.append(corr[i, :, -1:])
    return np.hstack(parts)


# =============================================================================
# Section 3: Silent-frame removal
# =============================================================================

def remove_silent_frames(
    x,
    y,
    range_val=40,
    N=410,
    K=205,
    vad_mask=None,
    edges_only=False,
    fill_short=None,
    dtw_path=None,
    return_mask=False,
    return_sample_mask=False,
    return_mapping=False,
):
    """
    Unified silent-frame removal with configurable behaviour.

    The function always returns ``(x_sil, y_sil, ...)`` as its first two
    elements.  All optional extras are appended in the order listed under
    *Returns* when their corresponding flag is True.

    Parameters
    ----------
    x : np.ndarray
        Clean (reference) audio signal, 1-D.
    y : np.ndarray
        Noisy / degraded audio signal, 1-D.
    range_val : float, optional
        Dynamic-range threshold in dB.  Frames more than ``range_val`` dB
        below the peak frame energy are classified as silent.  Default 40.
    N : int, optional
        Frame length in samples.  Default 410.
    K : int, optional
        Frame hop in samples (50 % overlap by default → K = N // 2 = 205).
    vad_mask : array-like of int/bool or None, optional
        Pre-computed frame-level binary VAD mask (1 / True = speech).
        When supplied, energy-based thresholding is skipped entirely and
        this mask drives frame selection instead.  Its length must equal
        the number of frames produced by ``np.arange(0, len(x) - N, K)``.
    edges_only : bool, optional
        When True, interior silent frames are *kept* — only leading and
        trailing silence is stripped.  Implemented by passing the energy
        mask through ``keep_zeros_edges_list`` before applying it.
        Has no effect when ``vad_mask`` is supplied (external mask used as-is).
        Default False.
    fill_short : int or None, optional
        When set to an integer *t*, silent gaps of *t* frames or fewer are
        bridged (filled to True) before the mask is applied.  Prevents
        over-segmentation from brief pauses inside words.  Applied *before*
        ``edges_only`` when both are set.  Default None.
    dtw_path : np.ndarray of shape (L, 2) or None, optional
        DTW alignment path ``[(x_frame, y_frame), ...]``.  When provided the
        function enters DTW-aware mode:

          - ``x`` is reconstructed from its own speech frames only.
          - ``y`` is reconstructed from the y-frames referenced by the
            surviving path entries (not mirroring x's frame mask).
          - The path is filtered and re-indexed to consecutive integers.

        ``return_mapping`` is only meaningful in this mode.  Default None.
    return_mask : bool, optional
        Append the frame-level boolean mask to the return tuple.
        In DTW mode the mask is indexed to the path rows
        (``msk[path[:, 0]]``).  Default False.
    return_sample_mask : bool, optional
        Append a sample-level uint8 mask (1 = speech, 0 = silence) to the
        return tuple.  Not meaningful in DTW mode.  Default False.
    return_mapping : bool, optional
        DTW mode only.  Append the dict mapping original x-frame indices to
        their re-indexed counterparts.  Requires ``dtw_path``.  Default False.

    Returns
    -------
    x_sil : np.ndarray
        Signal ``x`` with silent frames removed (overlap-add reconstructed).
    y_sil : np.ndarray
        Signal ``y`` with silent frames removed.
    path_mt : np.ndarray, shape (L', 2)  — DTW mode only
        Re-indexed alignment path after silent-frame removal.
    msk : np.ndarray of bool  — if ``return_mask=True``
        Frame-level boolean mask used for removal.
    sample_mask : np.ndarray of uint8  — if ``return_sample_mask=True``
        Sample-level speech / silence indicator.
    mappingx : dict  — DTW mode + ``return_mapping=True``
        ``{original_x_frame_idx: new_consecutive_idx}`` mapping.

    Examples
    --------
    # 1. Basic energy-based removal
    x_s, y_s, mask = remove_silent_frames(x, y, return_mask=True)

    # 2. Strip only leading/trailing silence; keep interior pauses
    x_s, y_s = remove_silent_frames(x, y, edges_only=True)

    # 3. Use a pre-computed VAD mask
    x_s, y_s, smask = remove_silent_frames(x, y, vad_mask=my_mask,
                                            return_sample_mask=True)

    # 4. Bridge silent gaps of ≤ 3 frames before removing
    x_s, y_s, mask = remove_silent_frames(x, y, fill_short=3, return_mask=True)

    # 5. DTW-aware removal with re-indexed path
    x_s, y_s, path_new = remove_silent_frames(x, y, dtw_path=path)

    # 6. Combine: bridge short silences, then strip edges, return mask
    x_s, y_s, mask = remove_silent_frames(x, y, fill_short=2, edges_only=True,
                                           return_mask=True)
    """
    x = np.asarray(x).flatten()
    y = np.asarray(y).flatten()
    N, K = int(N), int(K)

    # ------------------------------------------------------------------
    # Step 1 — Build the frame-level boolean mask
    # ------------------------------------------------------------------
    # DTW mode uses an inclusive upper bound (+1) so the last partial frame
    # is not lost when the path references it.
    end_offset = 1 if dtw_path is not None else 0
    frames = np.arange(0, x.shape[0] - N + end_offset, K)
    w = hann(N)

    if vad_mask is not None:
        # Use the caller-supplied mask directly; skip energy computation.
        msk = np.asarray(vad_mask, dtype=bool)
    else:
        # Energy-based thresholding on the clean reference signal.
        energy_db = np.full(len(frames), -np.inf)
        for j, frame in enumerate(frames):
            jj = np.arange(frame, frame + N)
            e = np.linalg.norm(x[jj] * w) / np.sqrt(N)
            if e > 0:
                energy_db[j] = 20.0 * np.log10(e)

        msk = (energy_db - np.max(energy_db) + range_val) > 0

        # Optional: bridge silent gaps shorter than fill_short frames.
        if fill_short is not None:
            msk = fill_short_silences(msk, int(fill_short))

        # Optional: keep interior silence, only strip leading/trailing edges.
        if edges_only:
            msk = keep_zeros_edges_list(msk)

    # ------------------------------------------------------------------
    # Step 2 — Reconstruct signals and (optionally) filter the DTW path
    # ------------------------------------------------------------------
    if dtw_path is not None:
        # -- DTW-aware mode --
        # Reconstruct x using only its own speech frames.
        x_sil = np.zeros_like(x)
        jj_o = None
        count = 0
        for j, frame in enumerate(frames):
            if msk[j] and frame + N < x.shape[0]:
                jj_i = np.arange(frame, frame + N)
                jj_o = np.arange(count * K, count * K + N)
                x_sil[jj_o] += x[jj_i] * w
                count += 1
        x_sil = x_sil[: jj_o[-1] + 1]  # type: ignore[index]

        # Filter path: keep only rows whose x-frame survives the mask.
        path = np.asarray(dtw_path)
        path_m = path[msk[path[:, 0]], :]

        # Reconstruct y from unique y-frame indices that survive in the path.
        _, unique_y_pos = np.unique(path_m[:, 1], return_index=True)
        masky = create_mask(list(unique_y_pos))

        y_sil = np.zeros_like(y)
        jj_oy = None
        count = 0
        frames_y = np.arange(0, y.shape[0] - N + 1, K)
        for j, frame in enumerate(frames_y):
            if j < len(masky) and masky[j] and frame + N < y.shape[0]:
                jj_iy = np.arange(frame, frame + N)
                jj_oy = np.arange(count * K, count * K + N)
                y_sil[jj_oy] += y[jj_iy] * w
                count += 1
        y_sil = y_sil[: jj_oy[-1] + 1]  # type: ignore[index]

        # Re-index path coordinates to consecutive integers starting at 0.
        p0_t, mappingx = transform_array(path_m[:, 0], return_mapping=True)
        p1_t = transform_array(path_m[:, 1])
        path_mt = np.array([p0_t, p1_t]).T

        result: list = [x_sil, y_sil, path_mt]
        if return_mask:
            result.append(msk[path[:, 0]])
        if return_mapping:
            result.append(mappingx)
        return tuple(result)

    else:
        # -- Standard (non-DTW) mode --
        # x and y share the same frame mask.
        x_sil = np.zeros_like(x)
        y_sil = np.zeros_like(y)
        sample_mask = np.zeros(len(x), dtype=np.uint8) if return_sample_mask else None
        jj_o = None
        count = 0

        for j, frame in enumerate(frames):
            if msk[j] and frame + N < y.shape[0]:
                jj_i = np.arange(frame, frame + N)
                jj_o = np.arange(count * K, count * K + N)
                x_sil[jj_o] += x[jj_i] * w
                y_sil[jj_o] += y[jj_i] * w
                if sample_mask is not None:
                    # Mark original sample positions as speech.
                    sample_mask[frame: frame + N] = 1
                count += 1

        x_sil = x_sil[: jj_o[-1] + 1]  # type: ignore[index]
        y_sil = y_sil[: jj_o[-1] + 1]  # type: ignore[index]

        result = [x_sil, y_sil]
        if return_mask:
            result.append(msk)
        if return_sample_mask:
            result.append(sample_mask)
        return tuple(result) if len(result) > 2 else (x_sil, y_sil)


# =============================================================================
# Section 4: Feature extraction
# =============================================================================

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


# =============================================================================
# Section 5: DTW alignment on STM features
# =============================================================================

def stm_dtw(X, Y, R, fs_signal, idx, clean=True):
    """
    Compute DTW alignment paths between STM features using selected channels.

    Parameters
    ----------
    X : np.ndarray
        STM feature tensor for the clean (unmodified) reference.
    Y : np.ndarray
        STM feature tensor for the degraded signal.
    R : np.ndarray
        STM feature tensor for the clean modified reference.
    fs_signal : int or float
        Sampling frequency (informational).
    idx : list of int
        Channel indices (out of 44 = 11*4) to use for alignment.
        e.g. [21, 22] selects two specific STM channels.
    clean : bool, optional
        If True, also compute path_c (clean reference vs. modified clean).
        If False, path_c is returned as an empty list.

    Returns
    -------
    pth : list of [np.ndarray or list, np.ndarray]
        [path_c, path_d] where each path is an (L, 2) array of (x_idx, y_idx).
    """
    # Flatten the (11, 4) channel grid into 44 channels
    X = X.reshape(11 * 4, X.shape[2], X.shape[3])
    Y = Y.reshape(11 * 4, Y.shape[2], Y.shape[3])

    # Select the requested subset of channels for DTW
    X = X[idx, :, :]
    Y = Y[idx, :, :]

    # Merge selected channels with the frequency-band axis for DTW
    X = X.reshape(len(idx) * X.shape[1], X.shape[2])
    Y = Y.reshape(len(idx) * Y.shape[1], Y.shape[2])

    if clean:
        R = R.reshape(11 * 4, R.shape[2], R.shape[3])
        R = R[idx, :, :]
        R = R.reshape(len(idx) * R.shape[1], R.shape[2])
        # Align clean reference vs. clean modified reference
        _, path_c_idx = linmdtw.linmdtw(X.T, R.T, do_gpu=True)
        path_c = np.array([(int(r[0]), int(r[1])) for r in np.array(path_c_idx)])
    else:
        path_c = []

    # Align clean reference vs. degraded signal
    _, path_d_idx = linmdtw.linmdtw(X.T, Y.T, do_gpu=True)
    path_d = np.array([(int(r[0]), int(r[1])) for r in np.array(path_d_idx)])

    return [path_c, path_d]


# =============================================================================
# Section 6: Intelligibility metrics
# =============================================================================

def fdtw_stgi(X, Y, pth):
    """
    DTW-aligned Spectro-Temporal Glimpse Index (STGI).

    Uses the DTW path to select time-aligned frames from the 4-D STM feature
    tensors, applies double normalisation, and compares per-band correlations
    against fixed thresholds to derive an intelligibility score.

    Parameters
    ----------
    X : np.ndarray, shape (11, 4, num_bands, num_frames)
        STM features of the clean reference signal.
    Y : np.ndarray, shape (11, 4, num_bands, num_frames)
        STM features of the degraded signal.
    pth : list of [np.ndarray, np.ndarray or list]
        DTW paths [path_c, path_d]. Empty list triggers identity alignment.

    Returns
    -------
    rho_c : float
        STGI score along path_c.
    rho_d : float
        STGI score along path_d.
    """
    # Per-band thresholds from the STGI paper
    thresholds = [
        [0.252, 0.347, 0.275, 0.189],
        [0.502, 0.495, 0.404, 0.279],
        [0.486, 0.444, 0.357, 0.247],
        [0.456, 0.405, 0.332, 0.229],
        [0.426, 0.361, 0.287, 0.191],
        [0.357, 0.299, 0.229, 0.150],
        [0.269, 0.228, 0.175, 0.114],
        [0.185, 0.158, 0.118, 0.075],
        [0.119, 0.103, 0.073, 0.047],
        [0.081, 0.067, 0.047, 0.030],
        [0.050, 0.043, 0.031, 0.020],
    ]
    eps = 1e-15
    N = 40  # Window length for short-time intelligibility
    rho = []

    if pth == []:
        p_c = np.array([np.arange(X.shape[-1]), np.arange(X.shape[-1])]).T
        pth = [p_c, []]

    for path in pth:
        if len(path) == 0:
            rho.append(0)
            continue

        ix = np.array(path)[:, 0]
        iy = np.array(path)[:, 1]

        # Select DTW-aligned frames from the 4-D STM tensors
        X_hat = X[:, :, :, ix]
        Y_hat = Y[:, :, :, iy]

        intell = np.zeros((X.shape[3] - N + 1,))

        for n in range(N - 1, X.shape[3]):
            X_seg = X_hat[..., (n - N + 1): n + 1]
            Y_seg = Y_hat[..., (n - N + 1): n + 1]

            # Add tiny noise, then normalise along time then frequency
            X_seg = X_seg + eps * np.random.rand(*X_seg.shape)
            Y_seg = Y_seg + eps * np.random.rand(*Y_seg.shape)

            X_seg = X_seg - np.expand_dims(np.mean(X_seg, axis=3), axis=3)
            Y_seg = Y_seg - np.expand_dims(np.mean(Y_seg, axis=3), axis=3)
            X_seg = X_seg / np.expand_dims(np.sqrt(np.sum(X_seg * X_seg, axis=3)), axis=3)
            Y_seg = Y_seg / np.expand_dims(np.sqrt(np.sum(Y_seg * Y_seg, axis=3)), axis=3)

            X_seg = X_seg - np.expand_dims(np.mean(X_seg, axis=2), axis=2)
            Y_seg = Y_seg - np.expand_dims(np.mean(Y_seg, axis=2), axis=2)
            X_seg = X_seg / np.expand_dims(np.sqrt(np.sum(X_seg * X_seg, axis=2)), axis=2)
            Y_seg = Y_seg / np.expand_dims(np.sqrt(np.sum(Y_seg * Y_seg, axis=2)), axis=2)

            d = np.squeeze(np.sum(X_seg * Y_seg, axis=2))
            d = np.squeeze(np.mean(d, axis=2))
            g = d > thresholds
            intell[n - N + 1] = np.mean(g[:])

        rho.append(np.mean(intell[:]))

    return rho[0], rho[1]


def fdtw_mean_pystgi(X, Y, pth):
    """
    DTW-aligned STGI with mean-frame averaging for repeated path positions.

    Repeated frames from DTW warping are averaged before threshold comparison,
    reducing artefacts caused by temporal stretching.

    Parameters
    ----------
    X : np.ndarray, shape (11, 4, num_bands, num_frames)
        STM features of the clean reference.
    Y : np.ndarray, shape (11, 4, num_bands, num_frames)
        STM features of the degraded signal.
    pth : list
        DTW paths (same format as fdtw_stgi).

    Returns
    -------
    rho_c, rho_d : float
        Mean-STGI scores for the two paths.
    """
    thresholds = [
        [0.252, 0.347, 0.275, 0.189],
        [0.502, 0.495, 0.404, 0.279],
        [0.486, 0.444, 0.357, 0.247],
        [0.456, 0.405, 0.332, 0.229],
        [0.426, 0.361, 0.287, 0.191],
        [0.357, 0.299, 0.229, 0.150],
        [0.269, 0.228, 0.175, 0.114],
        [0.185, 0.158, 0.118, 0.075],
        [0.119, 0.103, 0.073, 0.047],
        [0.081, 0.067, 0.047, 0.030],
        [0.050, 0.043, 0.031, 0.020],
    ]
    eps = 1e-12
    N = 40
    rho = []

    if pth == []:
        p_c = np.array([np.arange(X.shape[-1]), np.arange(X.shape[-1])]).T
        p_d = np.array([np.arange(Y.shape[-1]), np.arange(Y.shape[-1])]).T
        pth = [p_c, p_d]

    for path in pth:
        if len(path) == 0:
            rho.append(0)
            continue

        ix = np.array(path)[:, 0]
        iy = np.array(path)[:, 1]

        X_hat = X[:, :, :, ix]
        Y_hat = Y[:, :, :, iy]

        intellx = np.zeros((X.shape[3] - N + 1,))

        for n in range(N - 1, X.shape[3]):
            # Restrict to path entries whose x-index is in the current window
            seg_ix = np.where((ix >= n - N + 1) & (ix <= n))[0]
            u_seg_ix = np.arange(n - N + 1, n + 1)

            X_seg = X_hat[..., seg_ix]
            Y_seg = Y_hat[..., seg_ix]

            X_seg = X_seg + eps * np.random.rand(*X_seg.shape)
            Y_seg = Y_seg + eps * np.random.rand(*Y_seg.shape)

            X_seg = X_seg - np.expand_dims(np.mean(X_seg, axis=3), axis=3)
            Y_seg = Y_seg - np.expand_dims(np.mean(Y_seg, axis=3), axis=3)
            X_seg = X_seg / np.expand_dims(np.sqrt(np.sum(X_seg * X_seg, axis=3)), axis=3)
            Y_seg = Y_seg / np.expand_dims(np.sqrt(np.sum(Y_seg * Y_seg, axis=3)), axis=3)

            X_seg = X_seg - np.expand_dims(np.mean(X_seg, axis=2), axis=2)
            Y_seg = Y_seg - np.expand_dims(np.mean(Y_seg, axis=2), axis=2)
            X_seg = X_seg / np.expand_dims(np.sqrt(np.sum(X_seg * X_seg, axis=2)), axis=2)
            Y_seg = Y_seg / np.expand_dims(np.sqrt(np.sum(Y_seg * Y_seg, axis=2)), axis=2)

            d = np.squeeze(np.sum(X_seg * Y_seg, axis=2))

            # Average contributions from repeated x-frame positions
            averagex = [np.mean(d[:, :, ix[seg_ix] == index], axis=-1) for index in u_seg_ix]
            dx = np.array(averagex).mean(axis=0)
            gx = dx > thresholds
            intellx[n - N + 1] = np.mean(gx[:])

        rho.append(np.mean(intellx[:]))

    return rho[0], rho[1]


def pywstmi(X_hat, Y_hat, pth):
    """
    Weighted Spectro-Temporal Modulation Index (wSTMI).

    Computes the intelligibility score as a weighted linear combination of
    per-channel correlations between clean and degraded wSTMI feature tensors.

    Reference: Edraki et al., IEEE/ACM TASLP 29, 210-225 (2021).

    Parameters
    ----------
    X_hat : np.ndarray
        wSTMI features of the clean reference.
    Y_hat : np.ndarray
        wSTMI features of the degraded signal.
    pth : list
        DTW paths [path_c, path_d] or [] for identity alignment.

    Returns
    -------
    ro_c, ro_d : float
        wSTMI scores for the two paths.
    """
    # Per-channel weights and bias (Edraki et al. Table I)
    w = [[0.000, 0.031, 0.140],
         [0.013, 0.041, 0.055],
         [0.459, 0.528, 0.000],
         [0.151, 0.000, 0.000]]
    b = 0.16
    eps = 1e-15
    ro = []

    if pth == []:
        p_c = np.array([np.arange(X_hat.shape[-1]), np.arange(X_hat.shape[-1])]).T
        pth = [p_c, []]

    for path in pth:
        if len(path) == 0:
            ro.append(0)
            continue

        ix = np.array(path)[:, 0]
        iy = np.array(path)[:, 1]

        X = X_hat[:, :, :, ix]
        Y = Y_hat[:, :, :, iy]

        X = X + eps * np.random.rand(*X.shape)
        Y = Y + eps * np.random.rand(*Y.shape)

        # Zero-mean and unit-norm normalisation along the time axis
        X = X - np.expand_dims(np.mean(X, axis=3), axis=3)
        Y = Y - np.expand_dims(np.mean(Y, axis=3), axis=3)
        X = X / np.expand_dims(np.sqrt(np.sum(X * X, axis=3)), axis=3)
        Y = Y / np.expand_dims(np.sqrt(np.sum(Y * Y, axis=3)), axis=3)

        # Mean cross-correlation across time, weighted sum + bias
        rhos = np.mean(np.sum(X * Y, axis=3), axis=2)
        d = np.sum(w * rhos) + b
        ro.append(d)

    return ro[0], ro[1]


def pywstmi_mean(X_hat, Y_hat, pth):
    """
    wSTMI with mean-frame averaging for repeated DTW path entries.

    Parameters
    ----------
    X_hat : np.ndarray
        wSTMI features of the clean reference.
    Y_hat : np.ndarray
        wSTMI features of the degraded signal.
    pth : list
        DTW paths (same format as pywstmi).

    Returns
    -------
    ro_c, ro_d : float
        Mean-wSTMI scores.
    """
    w = [[0.000, 0.031, 0.140],
         [0.013, 0.041, 0.055],
         [0.459, 0.528, 0.000],
         [0.151, 0.000, 0.000]]
    b = 0.16
    eps = 1e-15
    ro = []

    if pth == []:
        p_c = np.array([np.arange(X_hat.shape[-1]), np.arange(X_hat.shape[-1])]).T
        p_d = np.array([np.arange(Y_hat.shape[-1]), np.arange(Y_hat.shape[-1])]).T
        pth = [p_c, p_d]

    for path in pth:
        if len(path) == 0:
            ro.append(0)
            continue

        ix = np.array(path)[:, 0]
        iy = np.array(path)[:, 1]
        X = X_hat[:, :, :, ix]
        Y = Y_hat[:, :, :, iy]

        u_seg_iy = np.arange(0, max(iy) + 1)
        seg_ix = np.arange(0, len(iy))

        X = X + eps * np.random.rand(*X.shape)
        Y = Y + eps * np.random.rand(*Y.shape)

        X = X - np.expand_dims(np.mean(X, axis=3), axis=3)
        Y = Y - np.expand_dims(np.mean(Y, axis=3), axis=3)
        X = X / np.expand_dims(np.sqrt(np.sum(X * X, axis=3)), axis=3)
        Y = Y / np.expand_dims(np.sqrt(np.sum(Y * Y, axis=3)), axis=3)

        rho = X * Y

        # Average contributions from repeated y-frame positions in the DTW path
        averagey = [np.mean(rho[:, :, :, iy[seg_ix] == index], axis=-1) for index in u_seg_iy]
        averagey = np.sum(averagey, axis=0)
        rhoy = np.mean(averagey, axis=2)
        dy = np.sum(w * rhoy) + b
        ro.append(dy)

    return ro[0], ro[1]


def stoi_simple(x, yd, pth, fs_sig, extended=True):
    """
    Short-Time Objective Intelligibility (STOI / eSTOI) with DTW alignment.

    Reference: Taal et al., ICASSP 2010; Jensen & Taal, IEEE TASLP 2016.

    Parameters
    ----------
    x : np.ndarray
        Clean reference signal (time domain).
    yd : np.ndarray
        Degraded signal (time domain).
    pth : list or []
        DTW paths [path_c, path_d].
    fs_sig : int or float
        Sampling frequency of the signals.
    extended : bool, optional
        If True, compute eSTOI (default True).

    Returns
    -------
    list of float
        [ce, cs, de, ds] — eSTOI/STOI for the clean path (ce, cs)
        and degraded path (de, ds).
    """
    if fs_sig != FS:
        x = utils.resample_oct(x, FS, fs_sig)
        yd = utils.resample_oct(yd, FS, fs_sig)
        fs_sig = FS

    x_spec = utils.stft(x, N_FRAME, NFFT, overlap=2).transpose()
    yd_spec = utils.stft(yd, N_FRAME, NFFT, overlap=2).transpose()

    if x_spec.shape[-1] < N_STOI:
        warnings.warn("Not enough STFT frames. Returning 1e-5.", RuntimeWarning)
        return 1e-5

    # 1/3-octave band energy envelopes
    x_tob = np.sqrt(np.matmul(OBM, np.square(np.abs(x_spec))))
    yd_tob = np.sqrt(np.matmul(OBM, np.square(np.abs(yd_spec))))
    num_fram = [x_tob.shape[1] - 1, yd_tob.shape[1] - 1]

    ce_cs_de_ds = []

    if pth == []:
        p_d = np.array([np.arange(yd_tob.shape[1]), np.arange(yd_tob.shape[1])]).T
        pth = [[], p_d]

    for path in pth:
        if len(path) == 0:
            ce_cs_de_ds.extend([0, 0])
            continue

        # Truncate path to avoid running past the shorter spectrogram
        isInArray_x = num_fram[0] in path[:, 0]
        min_fram_x = np.where(path[:, 0] == num_fram[0])[0] if isInArray_x else [path.shape[0] - 1]
        isInArray_y = num_fram[1] in path[:, 1]
        min_fram_y = np.where(path[:, 1] == num_fram[1])[0] if isInArray_y else [path.shape[0] - 1]

        if max(min_fram_x) <= max(min_fram_y):
            path = path[: max(min_fram_x) + 1, :]
        else:
            path = path[: max(min_fram_y) + 1, :]

        x_t = x_tob[:, path[:, 0]]
        yd_t = yd_tob[:, path[:, 1]]

        x_segments = np.array([x_t[:, m - N_STOI: m] for m in range(N_STOI, x_t.shape[1] + 1)])
        y_segments = np.array([yd_t[:, m - N_STOI: m] for m in range(N_STOI, yd_t.shape[1] + 1)])

        if extended:
            # eSTOI: double normalise then inner product
            x_n = row_col_normalize(x_segments)
            y_n = row_col_normalize(y_segments)
            ce_cs_de_ds.append(np.sum(x_n * y_n / N_STOI) / x_n.shape[0])

            # Standard STOI: normalise, clip at SDR bound, correlate
            normalization_consts = (
                np.linalg.norm(x_segments, axis=2, keepdims=True)
                / (np.linalg.norm(y_segments, axis=2, keepdims=True) + utils.EPS)
            )
            y_segments_normalized = y_segments * normalization_consts
            clip_value = 10 ** (-BETA / 20)
            y_primes = np.minimum(y_segments_normalized, x_segments * (1 + clip_value))
            y_primes -= np.mean(y_primes, axis=2, keepdims=True)
            x_segments -= np.mean(x_segments, axis=2, keepdims=True)
            y_primes /= (np.linalg.norm(y_primes, axis=2, keepdims=True) + utils.EPS)
            x_segments /= (np.linalg.norm(x_segments, axis=2, keepdims=True) + utils.EPS)
            correlations_components = y_primes * x_segments
            J = x_segments.shape[0]
            M = x_segments.shape[1]
            d = np.sum(correlations_components) / (J * M)
            ce_cs_de_ds.append(d)

    return ce_cs_de_ds


def stoi_mean_both(x, yd, pth, fs_sig, extended=True):
    """
    STOI / eSTOI with mean-frame averaging for repeated DTW path entries.

    Parameters
    ----------
    x : np.ndarray
        Clean reference signal.
    yd : np.ndarray
        Degraded signal.
    pth : list or []
        DTW paths [path_c, path_d].
    fs_sig : int or float
        Sampling frequency.
    extended : bool, optional
        Use eSTOI (default True).

    Returns
    -------
    list of float
        [ce, cs, de, ds] intelligibility scores.
    """
    if fs_sig != FS:
        x = utils.resample_oct(x, FS, fs_sig)
        yd = utils.resample_oct(yd, FS, fs_sig)
        fs_sig = FS

    x_spec = utils.stft(x, N_FRAME, NFFT, overlap=2).transpose()
    yd_spec = utils.stft(yd, N_FRAME, NFFT, overlap=2).transpose()

    if x_spec.shape[-1] < N_STOI:
        warnings.warn("Not enough STFT frames. Returning 1e-5.", RuntimeWarning)
        return 1e-5

    x_tob = np.sqrt(np.matmul(OBM, np.square(np.abs(x_spec))))
    yd_tob = np.sqrt(np.matmul(OBM, np.square(np.abs(yd_spec))))
    num_fram = [x_tob.shape[1] - 1, yd_tob.shape[1] - 1]

    if pth == []:
        p_c = np.array([np.arange(x_tob.shape[1]), np.arange(x_tob.shape[1])]).T
        p_d = np.array([np.arange(yd_tob.shape[1]), np.arange(yd_tob.shape[1])]).T
        pth = [p_c, p_d]

    ce_cs_de_ds = []

    for path in pth:
        if len(path) == 0:
            ce_cs_de_ds.extend([0, 0])
            continue

        ix = np.array(path)[:, 0]
        iy = np.array(path)[:, 1]

        isInArray_x = num_fram[0] in path[:, 0]
        min_fram_x = np.where(path[:, 0] == num_fram[0])[0] if isInArray_x else [path.shape[0] - 1]
        isInArray_y = num_fram[1] in path[:, 1]
        min_fram_y = np.where(path[:, 1] == num_fram[1])[0] if isInArray_y else [path.shape[0] - 1]

        if max(min_fram_x) <= max(min_fram_y):
            path = path[: max(min_fram_x) + 1, :]
        else:
            path = path[: max(min_fram_y) + 1, :]

        x_t = x_tob[:, path[:, 0]]
        yd_t = yd_tob[:, path[:, 1]]

        x_segments = np.array([x_t[:, m - N_STOI: m] for m in range(N_STOI, x_t.shape[1] + 1)])
        y_segments = np.array([yd_t[:, m - N_STOI: m] for m in range(N_STOI, yd_t.shape[1] + 1)])

        if extended:
            x_n = row_col_normalize(x_segments)
            y_n = row_col_normalize(y_segments)
            corr = x_n * y_n

            # Average repeated x-frame contributions, track how many were removed
            total_sum = 0
            num_repeated = 0
            for l, sub_seg in enumerate(corr):
                sub_seg = sub_seg.squeeze()
                seg_ix = ix[l: l + N_STOI]
                seg_iy = iy[l: l + N_STOI]
                path_sub = np.array([seg_ix, seg_iy]).T
                repeated_frames, to_exclude = repeated_indicesx(path_sub)
                for indices in repeated_frames:
                    mean_value = np.mean(sub_seg[:, indices], -1)
                    sub_seg[:, indices] = mean_value.reshape(-1, 1)
                mask_sub = np.ones(sub_seg.shape[1], dtype=bool)
                mask_sub[list(to_exclude)] = False
                masked_subseg = sub_seg[:, mask_sub]
                num_repeated += N_STOI - masked_subseg.shape[1]
                total_sum += np.sum(masked_subseg)

            diff = int(num_repeated / N_STOI)
            ce_cs_de_ds.append((total_sum / N_STOI) / (corr.shape[0] - diff))
            num_repeated = 0

            # Standard STOI with y-frame averaging
            normalization_consts = (
                np.linalg.norm(x_segments, axis=2, keepdims=True)
                / (np.linalg.norm(y_segments, axis=2, keepdims=True) + utils.EPS)
            )
            y_segments_normalized = y_segments * normalization_consts
            clip_value = 10 ** (-BETA / 20)
            y_primes = np.minimum(y_segments_normalized, x_segments * (1 + clip_value))
            y_primes -= np.mean(y_primes, axis=2, keepdims=True)
            x_segments -= np.mean(x_segments, axis=2, keepdims=True)
            y_primes /= (np.linalg.norm(y_primes, axis=2, keepdims=True) + utils.EPS)
            x_segments /= (np.linalg.norm(x_segments, axis=2, keepdims=True) + utils.EPS)
            corr = y_primes * x_segments

            sum_e = 0
            for l, sub_seg in enumerate(corr):
                sub_seg = sub_seg.squeeze()
                seg_ix = ix[l: l + N_STOI]
                seg_iy = iy[l: l + N_STOI]
                path_sub = np.array([seg_ix, seg_iy]).T
                repeated_frames, to_exclude = repeated_indicesy(path_sub)
                for indices in repeated_frames:
                    mean_value = np.mean(sub_seg[:, indices], -1)
                    sub_seg[:, indices] = mean_value.reshape(-1, 1)
                mask_sub = np.ones(sub_seg.shape[1], dtype=bool)
                mask_sub[list(to_exclude)] = False
                masked_subseg = sub_seg[:, mask_sub]
                num_repeated += N_STOI - masked_subseg.shape[1]
                sum_e += np.sum(masked_subseg)

            diff = int(num_repeated / N_STOI)
            J = corr.shape[0] - diff
            M = x_segments.shape[1]
            d = sum_e / (J * M)
            ce_cs_de_ds.append(d)

    return ce_cs_de_ds


# =============================================================================
# Section 7: Main evaluation pipeline
# =============================================================================

def run_evaluation(
    enhancement_algs,
    noise_types,
    snrs,
    clean_base_path,
    degraded_base_path,
    output_base_path,
    vad_mask_base_path=None,
    stm_idx=(21, 22),
    use_vad=True,
    use_edges=False,
    use_dtw_path=True,
):
    """
    Run the full SIP evaluation pipeline over a dataset.

    Dataset layout expected:
      clean audio   : <clean_base_path formatted with noise, snr>/*.wav
      degraded audio: <degraded_base_path formatted with alg, noise, snr>/*.wav

    For each file pair the function:
      1. Loads and resamples to 10 kHz.
      2. Removes silent frames (energy or VAD-mask based).
      3. Computes log-mel spectrograms and STM / wSTMI features.
      4. Computes DTW alignment paths via selected STM channels.
      5. Computes STGI, mean-STGI, wSTMI, mean-wSTMI, STOI, eSTOI.
      6. Saves scores to .mat files.

    Parameters
    ----------
    enhancement_algs : list of str
        Algorithm names, e.g. ['mod3', 'mod6', ...].
    noise_types : list of str
        Noise conditions, e.g. ['ssn', 'cs'].
    snrs : list of str
        SNR levels, e.g. ['Lo', 'Mid', 'Hi'].
    clean_base_path : str
        Path template for clean audio.
        Placeholders: {noise}, {snr}.
    degraded_base_path : str
        Path template for degraded audio.
        Placeholders: {alg}, {noise}, {snr}.
    output_base_path : str
        Root directory for output .mat files.
    vad_mask_base_path : str or None, optional
        Template path to VAD mask text files.
        Placeholders: {alg}, {noise}, {snr}, {role} (clean or degraded).
    stm_idx : tuple of int, optional
        STM channel indices for DTW (default (21, 22)).
    use_vad : bool, optional
        Apply external VAD masks if vad_mask_base_path is set.
    use_edges : bool, optional
        Use edge-preserving silence removal instead of plain energy RSF.
    use_dtw_path : bool, optional
        Compute DTW alignment paths (True) or use identity (False).
    """
    win_length = 25.6
    win_shift = win_length / 2
    freq_range = [64, min(np.floor(FS / 2), 12000)]
    num_bands = 130
    band_factor = 1
    r = 10  # suffix for output filenames

    for alg in enhancement_algs:
        scores_stgi = {}
        scores_wstmi = {}
        scores_estoi = {}
        scores_stoi = {}

        for noise in noise_types:
            for snr in snrs:
                rho_stgi = []
                rho_wstmi = []
                rho_estoi = []
                rho_stoi = []

                clean_dir = clean_base_path.format(noise=noise, snr=snr)
                deg_dir = degraded_base_path.format(alg=alg, noise=noise, snr=snr)

                files_c = np.sort(glob.glob(os.path.join(clean_dir, "*.wav")))
                files_d = np.sort(glob.glob(os.path.join(deg_dir, "*.wav")))

                temp_name = f"{alg}_{noise}_snr{snr}"
                print(f"Processing: {temp_name}")

                # Load external VAD masks if requested
                lines_cm, lines_dm = None, None
                if use_vad and vad_mask_base_path:
                    clean_mask_path = vad_mask_base_path.format(
                        alg=alg, noise=noise, snr=snr, role="clean"
                    )
                    deg_mask_path = vad_mask_base_path.format(
                        alg=alg, noise=noise, snr=snr, role="degraded"
                    )
                    with open(clean_mask_path) as fc, open(deg_mask_path) as fd:
                        lines_cm = fc.readlines()
                        lines_dm = fd.readlines()

                for fi in range(len(files_c)):
                    try:
                        # Load audio — clean is mono channel 0; degraded is sum of channels
                        y_c, fs_sig = sf.read(files_c[fi])
                        y_c = y_c[:, 0]
                        y_d_raw, _ = sf.read(files_d[fi], always_2d=True)
                        y_p = y_d_raw[:, 0]              # processed channel
                        y_d = y_d_raw[:, 0] + y_d_raw[:, 1]  # noisy mix

                        # Resample to target rate
                        if fs_sig != FS:
                            y_c = librosa.resample(y_c, orig_sr=fs_sig, target_sr=FS)
                            y_d = librosa.resample(y_d, orig_sr=fs_sig, target_sr=FS)
                            y_p = librosa.resample(y_p, orig_sr=fs_sig, target_sr=FS)
                            fs_sig = FS

                        # Apply chosen silence removal strategy.
                        # Base kwargs shared by every call.
                        _rsf = dict(range_val=DYN_RANGE, N=N_FRAME, K=N_FRAME // 2)

                        if use_vad and lines_cm is not None:
                            # Use caller-supplied frame-level VAD masks.
                            maskcv = [int(v.strip()) for v in lines_cm[fi].strip().split(",")[:-1]]
                            maskdv = [int(v.strip()) for v in lines_dm[fi].strip().split(",")[:-1]]
                            y_c, _ = remove_silent_frames(y_c, y_c, vad_mask=maskcv, **_rsf)
                            y_d, y_p = remove_silent_frames(y_d, y_p, vad_mask=maskdv, **_rsf)
                        else:
                            # Energy-based removal; optionally strip only leading/trailing silence.
                            y_c, _ = remove_silent_frames(y_c, y_c, edges_only=use_edges, **_rsf)
                            y_d, y_p = remove_silent_frames(y_d, y_p, edges_only=use_edges, **_rsf)

                        # Extract log-mel spectrograms
                        X_spec, _ = log_mel_spectrogram(
                            y_c, fs=fs_sig, win_shift=win_shift, win_length=win_length,
                            freq_range=freq_range, num_bands=num_bands, band_factor=band_factor,
                        )
                        Y_spec, _ = log_mel_spectrogram(
                            y_d, fs=fs_sig, win_shift=win_shift, win_length=win_length,
                            freq_range=freq_range, num_bands=num_bands, band_factor=band_factor,
                        )
                        R_spec, _ = log_mel_spectrogram(
                            y_p, fs=fs_sig, win_shift=win_shift, win_length=win_length,
                            freq_range=freq_range, num_bands=num_bands, band_factor=band_factor,
                        )

                        # Compute 4-D STM feature tensors
                        X, Y, R = get_segments_dtw(X_spec, Y_spec, R_spec, fs_sig)

                        # Compute DTW alignment paths (or use identity)
                        if use_dtw_path:
                            pth = stm_dtw(X, Y, R, fs_sig, idx=list(stm_idx), clean=False)
                            # Use only the degraded-signal path
                            pth = [[], pth[1]]
                        else:
                            pth = []

                        # --- eSTOI / STOI (mean-frame variant) ---
                        scores = stoi_mean_both(y_c, y_d, pth, fs_sig)
                        rho_estoi.append(np.round(scores[2], 4))  # eSTOI degraded path
                        rho_stoi.append(np.round(scores[3], 4))   # STOI  degraded path

                        # --- Mean-STGI ---
                        _, rho_d = fdtw_mean_pystgi(X, Y, pth)
                        rho_stgi.append(np.round(rho_d, 4))

                        # --- Mean-wSTMI ---
                        X_hat, Y_hat, _ = get_segments_wstmi_dtw(X_spec, Y_spec, Y_spec, fs_sig)
                        _, rho_d_w = pywstmi_mean(X_hat, Y_hat, pth)
                        rho_wstmi.append(np.round(rho_d_w, 4))

                    except Exception as e:
                        print(f"  Skipping file {fi}: {e}")
                        continue

                scores_stgi[temp_name] = rho_stgi
                scores_wstmi[temp_name] = rho_wstmi
                scores_estoi[temp_name] = rho_estoi
                scores_stoi[temp_name] = rho_stoi

                # Persist results as MATLAB .mat files
                for metric, data, subdir in [
                    ("stgi",  scores_stgi,  "stgi"),
                    ("wstmi", scores_wstmi, "wstmi"),
                    ("estoi", scores_estoi, "estoi"),
                    ("stoi",  scores_stoi,  "stoi"),
                ]:
                    out_dir = os.path.join(output_base_path, subdir)
                    os.makedirs(out_dir, exist_ok=True)
                    mat_path = os.path.join(out_dir, f"{alg}_scores_{r}_dtw_dp.mat")
                    scipy.io.savemat(mat_path, {f"scores_{metric}": data})

                print(f"  {temp_name} done.")


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Configuration — edit these paths and lists to match your dataset.
    # ------------------------------------------------------------------
    ENHANCEMENT_ALGS = [
        "mod3", "mod6", "mod8", "mod9", "mod10",
        "mod13", "mod15", "mod16", "mod17", "mod20",
    ]
    NOISE_TYPES = ["ssn", "cs"]
    SNRS = ["Lo", "Hi", "Mid"]

    # Directory containing clean reference audio:
    #   <CLEAN_BASE>/<noise>/snr<snr>/*.wav
    CLEAN_BASE = "/path/to/clean/{noise}/snr{snr}"

    # Directory containing degraded audio:
    #   <DEG_BASE>/<alg>/<noise>/snr<snr>/*.wav
    DEG_BASE = "/path/to/degraded/{alg}/{noise}/snr{snr}"

    # Directory where score .mat files are saved
    OUTPUT_BASE = "/path/to/output/sip_scores"

    # Optional: path template for pre-computed VAD mask files.
    # Set to None to use energy-based silence removal instead.
    VAD_MASK_BASE = None
    # Example: VAD_MASK_BASE = "/path/to/vad/{alg}/{noise}/snr{snr}/{role}.txt"

    run_evaluation(
        enhancement_algs=ENHANCEMENT_ALGS,
        noise_types=NOISE_TYPES,
        snrs=SNRS,
        clean_base_path=CLEAN_BASE,
        degraded_base_path=DEG_BASE,
        output_base_path=OUTPUT_BASE,
        vad_mask_base_path=VAD_MASK_BASE,
        stm_idx=(21, 22),
        use_vad=(VAD_MASK_BASE is not None),
        use_edges=False,
        use_dtw_path=True,
    )
