"""
constants.py
============
Global constants and pre-computed objects shared across all modules.

Import this module wherever FS, N_FRAME, OBM, etc. are needed.
"""

import warnings

import numpy as np
import utils

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Sampling / framing
# ---------------------------------------------------------------------------
FS       = 10000   # Target sampling frequency (Hz)
N_FRAME  = 256     # Frame length for VAD / STFT windowing (samples)

# ---------------------------------------------------------------------------
# STOI / eSTOI
# ---------------------------------------------------------------------------
NFFT     = 512     # FFT size
NUMBAND  = 15      # Number of 1/3-octave bands
MINFREQ  = 150     # Centre frequency of lowest band (Hz)
N_STOI   = 30      # Short-time segment length (frames)
BETA     = -15.0   # Lower SDR bound for STOI clipping (dB)

# ---------------------------------------------------------------------------
# Silence removal
# ---------------------------------------------------------------------------
DYN_RANGE = 40     # Dynamic-range threshold (dB); frames below this are silent

# ---------------------------------------------------------------------------
# Numerical
# ---------------------------------------------------------------------------
EPS = np.finfo("float").eps

# ---------------------------------------------------------------------------
# Pre-computed 1/3-octave band matrix (used by STOI / eSTOI)
# ---------------------------------------------------------------------------
OBM, CF = utils.thirdoct(FS, NFFT, NUMBAND, MINFREQ)
