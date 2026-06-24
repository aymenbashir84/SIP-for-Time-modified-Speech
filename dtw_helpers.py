"""
dtw_helpers.py
==============
Utilities for handling repeated frame indices in DTW alignment paths and
for reconstructing correlation matrices from segmented arrays.

Used by the intelligibility metrics (metrics.py) to correctly average
frames that appear more than once due to path warping.
"""

import numpy as np
from collections import defaultdict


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

    # Merge y-axis repeats into the combined list if not already present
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
