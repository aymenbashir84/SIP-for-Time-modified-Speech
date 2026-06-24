"""
silence_removal.py
==================
Unified silent-frame removal for clean / degraded speech pairs.

The single public function ``remove_silent_frames`` handles all removal
strategies via keyword arguments:

  - Energy-based thresholding (default)
  - External VAD mask (``vad_mask``)
  - Edge-only stripping (``edges_only``)
  - Short-silence bridging (``fill_short``)
  - DTW-path-aware removal with path re-indexing (``dtw_path``)
"""

import numpy as np
from scipy.signal.windows import hann

from utils_helpers import (
    create_mask,
    fill_short_silences,
    keep_zeros_edges_list,
    transform_array,
)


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

    # 4. Bridge silent gaps of <= 3 frames before removing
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
