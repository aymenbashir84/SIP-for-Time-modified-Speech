"""
utils_helpers.py
================
General-purpose helper functions used across the pipeline:
  - Binary mask construction / manipulation
  - Array re-indexing
  - Normalisation utilities

None of these functions depend on audio data directly.
"""

import numpy as np

from constants import EPS


# ---------------------------------------------------------------------------
# Mask construction
# ---------------------------------------------------------------------------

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
    starts = np.where(diffs == -1)[0]   # silence start positions
    ends   = np.where(diffs ==  1)[0]   # silence end positions

    for s, e in zip(starts, ends):
        if (e - s) <= threshold:
            modified[s:e] = 1

    return modified


# ---------------------------------------------------------------------------
# Array re-indexing
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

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
    # Row normalisation (along last axis — time within each segment)
    x_normed = x + EPS * np.random.standard_normal(x.shape)
    x_normed -= np.mean(x_normed, axis=-1, keepdims=True)
    x_normed += EPS * np.random.standard_normal(x_normed.shape)
    x_inv   = 1.0 / np.sqrt(vect_two_norm(x_normed))
    x_diags = np.array([np.diag(x_inv[i].reshape(-1)) for i in range(x_inv.shape[0])])
    x_normed = np.matmul(x_diags, x_normed)

    # Column normalisation (along frequency axis)
    x_normed += EPS * np.random.standard_normal(x_normed.shape)
    x_normed -= np.mean(x_normed, axis=1, keepdims=True)
    x_normed += EPS * np.random.standard_normal(x_normed.shape)
    x_inv   = 1.0 / np.sqrt(vect_two_norm(x_normed, axis=1))
    x_diags = np.array([np.diag(x_inv[i].reshape(-1)) for i in range(x_inv.shape[0])])
    x_normed = np.matmul(x_normed, x_diags)

    return x_normed
