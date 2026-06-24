"""
metrics.py
==========
Speech intelligibility metrics for the SIP pipeline:

  - fdtw_stgi        : DTW-aligned Spectro-Temporal Glimpse Index (STGI)
  - fdtw_mean_pystgi : Mean-frame STGI (averages repeated DTW positions)
  - pywstmi          : Weighted Spectro-Temporal Modulation Index (wSTMI)
  - pywstmi_mean     : Mean-frame wSTMI
  - stoi_simple      : STOI / eSTOI with DTW alignment
  - stoi_mean_both   : STOI / eSTOI with mean-frame averaging

All functions accept a ``pth`` argument — a list [path_c, path_d] of DTW
alignment paths.  Passing an empty list ``[]`` triggers identity alignment
(no warping).
"""

import warnings

import numpy as np

import utils
from constants import FS, NFFT, N_FRAME, N_STOI, BETA, OBM
from dtw_helpers import repeated_indicesx, repeated_indicesy
from utils_helpers import row_col_normalize


# ---------------------------------------------------------------------------
# STGI
# ---------------------------------------------------------------------------

# Per-band thresholds from the STGI paper (11 spectral x 4 temporal channels)
_STGI_THRESHOLDS = [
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
    eps = 1e-15
    N = 40  # Short-time window length (frames)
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
            g = d > _STGI_THRESHOLDS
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
            gx = dx > _STGI_THRESHOLDS
            intellx[n - N + 1] = np.mean(gx[:])

        rho.append(np.mean(intellx[:]))

    return rho[0], rho[1]


# ---------------------------------------------------------------------------
# wSTMI
# ---------------------------------------------------------------------------

# Per-channel weights and bias (Edraki et al. Table I)
_WSTMI_W = [
    [0.000, 0.031, 0.140],
    [0.013, 0.041, 0.055],
    [0.459, 0.528, 0.000],
    [0.151, 0.000, 0.000],
]
_WSTMI_B = 0.16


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
        d = np.sum(_WSTMI_W * rhos) + _WSTMI_B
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
        dy = np.sum(_WSTMI_W * rhoy) + _WSTMI_B
        ro.append(dy)

    return ro[0], ro[1]


# ---------------------------------------------------------------------------
# STOI / eSTOI
# ---------------------------------------------------------------------------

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
        x  = utils.resample_oct(x,  FS, fs_sig)
        yd = utils.resample_oct(yd, FS, fs_sig)
        fs_sig = FS

    x_spec  = utils.stft(x,  N_FRAME, NFFT, overlap=2).transpose()
    yd_spec = utils.stft(yd, N_FRAME, NFFT, overlap=2).transpose()

    if x_spec.shape[-1] < N_STOI:
        warnings.warn("Not enough STFT frames. Returning 1e-5.", RuntimeWarning)
        return 1e-5

    # 1/3-octave band energy envelopes
    x_tob  = np.sqrt(np.matmul(OBM, np.square(np.abs(x_spec))))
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
        min_fram_x  = np.where(path[:, 0] == num_fram[0])[0] if isInArray_x else [path.shape[0] - 1]
        isInArray_y = num_fram[1] in path[:, 1]
        min_fram_y  = np.where(path[:, 1] == num_fram[1])[0] if isInArray_y else [path.shape[0] - 1]

        if max(min_fram_x) <= max(min_fram_y):
            path = path[: max(min_fram_x) + 1, :]
        else:
            path = path[: max(min_fram_y) + 1, :]

        x_t  = x_tob[:,  path[:, 0]]
        yd_t = yd_tob[:, path[:, 1]]

        x_segments = np.array([x_t[:,  m - N_STOI: m] for m in range(N_STOI, x_t.shape[1]  + 1)])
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
            y_primes   -= np.mean(y_primes,   axis=2, keepdims=True)
            x_segments -= np.mean(x_segments, axis=2, keepdims=True)
            y_primes   /= (np.linalg.norm(y_primes,   axis=2, keepdims=True) + utils.EPS)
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
        x  = utils.resample_oct(x,  FS, fs_sig)
        yd = utils.resample_oct(yd, FS, fs_sig)
        fs_sig = FS

    x_spec  = utils.stft(x,  N_FRAME, NFFT, overlap=2).transpose()
    yd_spec = utils.stft(yd, N_FRAME, NFFT, overlap=2).transpose()

    if x_spec.shape[-1] < N_STOI:
        warnings.warn("Not enough STFT frames. Returning 1e-5.", RuntimeWarning)
        return 1e-5

    x_tob  = np.sqrt(np.matmul(OBM, np.square(np.abs(x_spec))))
    yd_tob = np.sqrt(np.matmul(OBM, np.square(np.abs(yd_spec))))
    num_fram = [x_tob.shape[1] - 1, yd_tob.shape[1] - 1]

    if pth == []:
        p_c = np.array([np.arange(x_tob.shape[1]),  np.arange(x_tob.shape[1])]).T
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
        min_fram_x  = np.where(path[:, 0] == num_fram[0])[0] if isInArray_x else [path.shape[0] - 1]
        isInArray_y = num_fram[1] in path[:, 1]
        min_fram_y  = np.where(path[:, 1] == num_fram[1])[0] if isInArray_y else [path.shape[0] - 1]

        if max(min_fram_x) <= max(min_fram_y):
            path = path[: max(min_fram_x) + 1, :]
        else:
            path = path[: max(min_fram_y) + 1, :]

        x_t  = x_tob[:,  path[:, 0]]
        yd_t = yd_tob[:, path[:, 1]]

        x_segments = np.array([x_t[:,  m - N_STOI: m] for m in range(N_STOI, x_t.shape[1]  + 1)])
        y_segments = np.array([yd_t[:, m - N_STOI: m] for m in range(N_STOI, yd_t.shape[1] + 1)])

        if extended:
            x_n = row_col_normalize(x_segments)
            y_n = row_col_normalize(y_segments)
            corr = x_n * y_n

            # Average repeated x-frame contributions
            total_sum    = 0
            num_repeated = 0
            for l, sub_seg in enumerate(corr):
                sub_seg  = sub_seg.squeeze()
                seg_ix   = ix[l: l + N_STOI]
                seg_iy   = iy[l: l + N_STOI]
                path_sub = np.array([seg_ix, seg_iy]).T
                repeated_frames, to_exclude = repeated_indicesx(path_sub)
                for indices in repeated_frames:
                    mean_value = np.mean(sub_seg[:, indices], -1)
                    sub_seg[:, indices] = mean_value.reshape(-1, 1)
                mask_sub = np.ones(sub_seg.shape[1], dtype=bool)
                mask_sub[list(to_exclude)] = False
                masked_subseg = sub_seg[:, mask_sub]
                num_repeated += N_STOI - masked_subseg.shape[1]
                total_sum    += np.sum(masked_subseg)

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
            y_primes   -= np.mean(y_primes,   axis=2, keepdims=True)
            x_segments -= np.mean(x_segments, axis=2, keepdims=True)
            y_primes   /= (np.linalg.norm(y_primes,   axis=2, keepdims=True) + utils.EPS)
            x_segments /= (np.linalg.norm(x_segments, axis=2, keepdims=True) + utils.EPS)
            corr = y_primes * x_segments

            sum_e = 0
            for l, sub_seg in enumerate(corr):
                sub_seg  = sub_seg.squeeze()
                seg_ix   = ix[l: l + N_STOI]
                seg_iy   = iy[l: l + N_STOI]
                path_sub = np.array([seg_ix, seg_iy]).T
                repeated_frames, to_exclude = repeated_indicesy(path_sub)
                for indices in repeated_frames:
                    mean_value = np.mean(sub_seg[:, indices], -1)
                    sub_seg[:, indices] = mean_value.reshape(-1, 1)
                mask_sub = np.ones(sub_seg.shape[1], dtype=bool)
                mask_sub[list(to_exclude)] = False
                masked_subseg = sub_seg[:, mask_sub]
                num_repeated += N_STOI - masked_subseg.shape[1]
                sum_e        += np.sum(masked_subseg)

            diff = int(num_repeated / N_STOI)
            J = corr.shape[0] - diff
            M = x_segments.shape[1]
            d = sum_e / (J * M)
            ce_cs_de_ds.append(d)

    return ce_cs_de_ds
