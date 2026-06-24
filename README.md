# HurryII SIP — Speech Intelligibility Prediction Pipeline

A DTW-aligned speech intelligibility evaluation framework for the **HurryII** dataset. Given pairs of clean and degraded speech files, it removes silence, extracts spectro-temporal features, aligns signals with Dynamic Time Warping, and scores intelligibility using four metrics: STGI, wSTMI, STOI, and eSTOI.

---

## Quick Overview

```
main.py  →  silence_removal / features / dtw_alignment / metrics
```

You configure paths in `main.py`, run it, and get `.mat` score files out.

---

## Project Files

```
.
├── main.py               # ← Start here. Configuration + pipeline logic.
├── constants.py          # Global constants (sample rate, frame size, etc.)
├── utils_helpers.py      # Mask and normalisation helpers
├── dtw_helpers.py        # DTW repeated-frame index utilities
├── silence_removal.py    # Unified silence removal function
├── features.py           # Log-mel and STM feature extraction
├── dtw_alignment.py      # GPU-accelerated DTW alignment
├── metrics.py            # STGI, wSTMI, STOI, eSTOI scoring
├── si_utils.py           # Project-local module — place manually (see below)
├── utils.py              # Project-local module — place manually (see below)
├── sip_legacy.py         # Original notebook code, kept for reference only
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container definition
└── .dockerignore         # Files excluded from Docker build context
```

---

## Option A — Run Locally

### Step 1: Check Python version

`linmdtw` (the DTW library) does **not** work with Python 3.12 or 3.13. Use **Python 3.11**.

```bash
python --version   # must be 3.11.x
```

If you use Miniconda or Anaconda, create a dedicated environment:

```bash
conda create -n sip python=3.11
conda activate sip
```

### Step 2: Install dependencies

Because `linmdtw` requires Cython at build time, install in two separate steps:

```bash
pip install "Cython<3" setuptools wheel numpy
pip install --no-build-isolation -r requirements.txt
```

> **Why two steps?** `linmdtw 0.1.7` compiles Cython extensions during install. It needs Cython < 3 (the API changed in 3.x) and numpy headers to already be present. `--no-build-isolation` tells pip to use the Cython/numpy you just installed rather than spinning up a fresh empty build environment.

### Step 3: Add the project-local modules

Two modules are not on PyPI — copy them into the same folder as `main.py`:

| File | What it provides |
|---|---|
| `si_utils.py` | `log_mel_spectrogram`, `sgbfb` |
| `utils.py` | `thirdoct`, `stft`, `resample_oct`, `EPS` |

### Step 4: Configure paths in `main.py`

Open `main.py` and set the three path templates:

```python
# Adjust to match your actual folder layout
CLEAN_BASE  = "G:/My Drive/HurryII_resampled/clean/{noise}/snr{snr}"
DEG_BASE    = "G:/My Drive/HurryII_resampled/degraded/{alg}/{noise}/snr{snr}"
OUTPUT_BASE = "G:/My Drive/HurryII_resampled/sip_scores"
```

The `{noise}`, `{snr}`, and `{alg}` placeholders are filled automatically for each condition. Also confirm these lists match your dataset:

```python
ENHANCEMENT_ALGS = ["mod3", "mod6", ...]   # algorithm subfolder names
NOISE_TYPES      = ["ssn", "cs"]           # noise subfolder names
SNRS             = ["Lo", "Mid", "Hi"]     # SNR subfolder names
```

### Step 5: Run

```bash
python main.py
```

Scores are saved as `.mat` files under `OUTPUT_BASE/stgi/`, `OUTPUT_BASE/wstmi/`, etc.

---

## Option B — Run with Docker

Docker handles the Python version and all dependencies automatically. You only need [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed.

### Step 1: Build the image

From the project folder (where the `Dockerfile` lives):

```bash
docker build -t hurryii-sip .
```

This takes a few minutes the first time. Subsequent builds are cached.

### Step 2: Configure paths in `main.py` for the container

Inside the container, your data will be mounted at `/data` and output goes to `/output`. Set:

```python
CLEAN_BASE  = "/data/clean/{noise}/snr{snr}"
DEG_BASE    = "/data/degraded/{alg}/{noise}/snr{snr}"
OUTPUT_BASE = "/output/sip_scores"
```

Then rebuild so the container picks up the change:

```bash
docker build -t hurryii-sip .
```

### Step 3: Run the container

Mount your local data folder to `/data` and an output folder to `/output`:

**Windows (PowerShell):**
```powershell
docker run --rm `
  -v "G:\My Drive\HurryII_resampled:/data" `
  -v "G:\My Drive\HurryII_resampled\sip_scores:/output" `
  hurryii-sip
```

**Linux / macOS:**
```bash
docker run --rm \
  -v "/path/to/HurryII_resampled:/data" \
  -v "/path/to/output:/output" \
  hurryii-sip
```

> **Tip:** The `-v` flag mounts a folder from your computer into the container. `G:\My Drive\HurryII_resampled` becomes `/data` inside the container.

### GPU support (optional)

If you have an NVIDIA GPU:

1. Swap the base image in `Dockerfile`:
   ```dockerfile
   FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04
   ```
2. Add `--gpus all` to the run command:
   ```powershell
   docker run --rm --gpus all `
     -v "G:\My Drive\HurryII_resampled:/data" `
     -v "G:\My Drive\HurryII_resampled\sip_scores:/output" `
     hurryii-sip
   ```

Without a GPU, DTW runs on CPU — slower but correct.

---

## Dataset Layout

```
HurryII_resampled/
├── clean/
│   └── {noise}/
│       └── snr{snr}/
│           └── *.wav          ← mono WAV files
└── degraded/
    └── {alg}/
        └── {noise}/
            └── snr{snr}/
                └── *.wav      ← stereo WAV: ch0 = processed, ch1 = noise
```

Files are paired by sorted alphabetical order — the Nth clean file pairs with the Nth degraded file. Both directories must have the same count per condition.

### VAD masks (optional)

Pre-computed frame-level binary masks can replace energy-based silence detection. One text file per condition, one line per utterance, comma-separated integers (`1` = speech, `0` = silence):

```
1,1,0,0,1,1,1,0,
```

Set the path template in `main.py`:

```python
VAD_MASK_BASE = "/data/vad/{alg}/{noise}/snr{snr}/{role}.txt"
# {role} is either "clean" or "degraded"
```

Leave as `None` to use energy-based silence removal.

---

## Output

```
OUTPUT_BASE/
├── stgi/    {alg}_scores_10_dtw_dp.mat   → variable: scores_stgi
├── wstmi/   {alg}_scores_10_dtw_dp.mat   → variable: scores_wstmi
├── estoi/   {alg}_scores_10_dtw_dp.mat   → variable: scores_estoi
└── stoi/    {alg}_scores_10_dtw_dp.mat   → variable: scores_stoi
```

Each `.mat` variable is a dict: `{"alg_noise_snrX": [score_utt1, score_utt2, ...]}`.

---

## Module Reference

### `main.py`

Contains both the configuration block and the `run_evaluation()` function. Edit the configuration at the bottom and run directly with `python main.py`. Can also be imported:

```python
from main import run_evaluation

run_evaluation(
    enhancement_algs=["mod3", "mod6"],
    noise_types=["ssn"],
    snrs=["Lo", "Mid"],
    clean_base_path="/data/clean/{noise}/snr{snr}",
    degraded_base_path="/data/degraded/{alg}/{noise}/snr{snr}",
    output_base_path="/output/sip_scores",
    vad_mask_base_path=None,
    stm_idx=(21, 22),
    use_vad=False,
    use_edges=False,
    use_dtw_path=True,
)
```

---

### `constants.py`

Global constants, imported everywhere. Nothing to call directly.

| Name | Value | Description |
|---|---|---|
| `FS` | 10000 | Target sample rate (Hz) |
| `N_FRAME` | 256 | Frame length for VAD / STFT |
| `NFFT` | 512 | FFT size for STOI |
| `DYN_RANGE` | 40 | Silence threshold (dB) |
| `OBM` | — | Pre-computed 1/3-octave band matrix |

---

### `silence_removal.py` — `remove_silent_frames()`

One function with all silence removal modes built in.

```python
from silence_removal import remove_silent_frames

# Default: energy-based removal
x_clean, y_clean = remove_silent_frames(x, y)

# Supply an external VAD binary mask
x_clean, y_clean = remove_silent_frames(x, y, vad_mask=my_mask)

# Keep interior pauses — strip only leading/trailing silence
x_clean, y_clean = remove_silent_frames(x, y, edges_only=True)

# Bridge silence gaps ≤ 3 frames
x_clean, y_clean = remove_silent_frames(x, y, fill_short=3)

# Return the frame mask too
x_clean, y_clean, mask = remove_silent_frames(x, y, return_mask=True)

# DTW-aware: remove frames and re-index the alignment path
x_clean, y_clean, new_path = remove_silent_frames(x, y, dtw_path=path)
```

Key parameters: `range_val` (dB threshold, default 40), `N` (frame length), `K` (hop), `vad_mask`, `edges_only`, `fill_short`, `dtw_path`.

---

### `features.py`

| Function | Description |
|---|---|
| `get_segments_dtw(X, Y, R, fs)` | STM filter bank (11×4 channels) → tensors for STGI |
| `get_segments_wstmi_dtw(X, Y, R, fs)` | wSTMI filter bank (Edraki et al. frequencies) |
| `get_paths_mfcc(X, Y, R, fs)` | DTW paths from MFCC features (CPU fallback) |

All three take log-mel spectrograms from `si_utils.log_mel_spectrogram`.

---

### `dtw_alignment.py` — `stm_dtw()`

```python
from dtw_alignment import stm_dtw

paths = stm_dtw(X, Y, R, fs, idx=[21, 22], clean=False)
# paths[0] = clean-signal path
# paths[1] = degraded-signal path
# each is an (L, 2) array of (x_frame, y_frame) pairs
```

`idx` selects which of the 44 STM channels (11 spectral × 4 temporal) to use. Channels 21–22 are the default.

---

### `metrics.py`

Each function takes `pth = [path_c, path_d]` (or `[]` for identity / no warping).

| Function | Returns | Metric |
|---|---|---|
| `fdtw_stgi(X, Y, pth)` | `(rho_c, rho_d)` | STGI |
| `fdtw_mean_pystgi(X, Y, pth)` | `(rho_c, rho_d)` | Mean-STGI |
| `pywstmi(X_hat, Y_hat, pth)` | `(ro_c, ro_d)` | wSTMI |
| `pywstmi_mean(X_hat, Y_hat, pth)` | `(ro_c, ro_d)` | Mean-wSTMI |
| `stoi_simple(x, yd, pth, fs)` | `[ce, cs, de, ds]` | eSTOI + STOI |
| `stoi_mean_both(x, yd, pth, fs)` | `[ce, cs, de, ds]` | eSTOI + STOI (mean-frame) |

Return convention: `c` = clean path, `d` = degraded path, `e` = eSTOI, `s` = STOI.

---

## Import Dependency Graph

```
main.py
  ├── silence_removal.py
  │     └── utils_helpers.py
  │           └── constants.py
  ├── features.py
  ├── dtw_alignment.py
  └── metrics.py
        ├── utils_helpers.py
        ├── dtw_helpers.py
        └── constants.py
```

No circular imports. `constants.py` is the only shared leaf.

---

## References

1. Bashir, A., Wang, H., Edraki, A., Chan, W.-Y., Jensen, J. Intelligibility Prediction for Time-Modified Speech Signals Using Spectro-Temporal Modulation Features. Interspeech 2025.
2. A. Edraki, W.-Y. Chan, J. Jensen, & D. Fogerty, "Speech Intelligibility Prediction Using Spectro-Temporal Modulation Analysis," IEEE/ACM TASLP 29, 210–225 (2021).
3. C. H. Taal et al., "A Short-Time Objective Intelligibility Measure for Time-Frequency Weighted Noisy Speech," ICASSP 2010.
4. J. Jensen and C. H. Taal, "An Algorithm for Predicting the Intelligibility of Speech Masked by Modulated Noise Maskers," IEEE TASLP 2016.
