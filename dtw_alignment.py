"""
dtw_alignment.py
================
DTW alignment on STM (Spectro-Temporal Modulation) feature tensors.

The main function ``stm_dtw`` selects a subset of STM channels, flattens
them, and calls GPU-accelerated linear-memory DTW (linmdtw) to produce
alignment paths used by the downstream intelligibility metrics.
"""

import numpy as np
import linmdtw


def stm_dtw(X, Y, R, fs_signal, idx, clean=True):
    """
    Compute DTW alignment paths between STM features using selected channels.

    Parameters
    ----------
    X : np.ndarray
        STM feature tensor for the clean (unmodified) reference,
        shape (11, 4, num_bands, num_frames).
    Y : np.ndarray
        STM feature tensor for the degraded signal, same shape as X.
    R : np.ndarray
        STM feature tensor for the clean modified reference, same shape as X.
    fs_signal : int or float
        Sampling frequency (informational; processing targets 10 000 Hz).
    idx : list of int
        Channel indices (out of 44 = 11 * 4) to use for alignment.
        e.g. [21, 22] selects two mid-range STM channels.
    clean : bool, optional
        If True, also compute path_c (clean reference vs. modified clean).
        If False, path_c is returned as an empty list.  Default True.

    Returns
    -------
    pth : list of [np.ndarray or list, np.ndarray]
        [path_c, path_d] where each path is an (L, 2) array of
        (x_frame_idx, y_frame_idx) pairs.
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
