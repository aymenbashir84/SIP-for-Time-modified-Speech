"""
main.py
=======
HurryII SIP evaluation pipeline — entry point and pipeline logic.

Edit the configuration block at the bottom of this file to match your
dataset layout, then run:

    python main.py
"""

import os
import glob

import numpy as np
import scipy.io
import soundfile as sf
import librosa

from si_utils import log_mel_spectrogram

from constants import FS, DYN_RANGE, N_FRAME
from silence_removal import remove_silent_frames
from features import get_segments_dtw, get_segments_wstmi_dtw
from dtw_alignment import stm_dtw
from metrics import fdtw_mean_pystgi, pywstmi_mean, stoi_mean_both


# ===========================================================================
# Pipeline
# ===========================================================================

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

    For each (alg, noise, snr) combination the function:
      1. Loads and resamples audio to 10 kHz.
      2. Removes silent frames (energy-based or VAD-mask based).
      3. Computes log-mel spectrograms and STM / wSTMI feature tensors.
      4. Computes DTW alignment paths from selected STM channels.
      5. Scores intelligibility: mean-STGI, mean-wSTMI, eSTOI, STOI.
      6. Saves scores to .mat files under output_base_path.

    Parameters
    ----------
    enhancement_algs : list of str
        Names of the enhancement algorithms to evaluate.
        These must match the subfolder names inside degraded_base_path.
        Example: ['mod3', 'mod6', 'mod8', 'mod9']

    noise_types : list of str
        Noise condition names. Must match subfolder names in the dataset.
        Example: ['ssn', 'cs']
        - 'ssn' = Speech-Shaped Noise
        - 'cs'  = Competing Speaker

    snrs : list of str
        SNR level identifiers. Must match subfolder names in the dataset.
        Example: ['Lo', 'Mid', 'Hi']

    clean_base_path : str
        Path template for the clean reference audio folder.
        Use {noise} and {snr} as placeholders — they are filled automatically.
        Example: '/data/clean/{noise}/snr{snr}'
        Each resolved folder must contain .wav files (mono, any sample rate).

    degraded_base_path : str
        Path template for the degraded audio folder.
        Use {alg}, {noise}, {snr} as placeholders.
        Example: '/data/degraded/{alg}/{noise}/snr{snr}'
        Each resolved folder must contain .wav files (stereo):
          - channel 0: processed/enhanced speech
          - channel 1: noise signal
        Files are paired with clean by sorted alphabetical order — both
        folders must contain the same number of .wav files per condition.

    output_base_path : str
        Root directory where score .mat files are written.
        Four subdirectories are created automatically:
          output_base_path/stgi/   → scores_stgi
          output_base_path/wstmi/  → scores_wstmi
          output_base_path/estoi/  → scores_estoi
          output_base_path/stoi/   → scores_stoi
        Each .mat file is named: {alg}_scores_10_dtw_dp.mat
        and contains a dict keyed by '{alg}_{noise}_snr{snr}'.

    vad_mask_base_path : str or None, optional  (default: None)
        Path template for pre-computed frame-level VAD mask text files.
        Use {alg}, {noise}, {snr}, {role} as placeholders.
        Example: '/data/vad/{alg}/{noise}/snr{snr}/{role}.txt'
          - {role} is either 'clean' or 'degraded'
        File format: one line per utterance, comma-separated integers,
          1 = speech frame, 0 = silence frame. Example line: '1,1,0,0,1,1,'
        When None (default), energy-based silence removal is used instead.
        See silence_removal.py → remove_silent_frames() for full details.

    stm_idx : tuple of int, optional  (default: (21, 22))
        Indices of the STM channels used for DTW alignment.
        Channels are indexed 0–43, corresponding to an 11×4 grid of
        spectral × temporal modulation frequencies (flattened row-major).
        Only applies when use_dtw_path=True.
        Changing these indices affects alignment quality — channels 21–22
        are mid-range and were found to work well empirically.
        See dtw_alignment.py → stm_dtw() for the full channel layout.

    use_vad : bool, optional  (default: True)
        Whether to apply VAD-mask-based silence removal when
        vad_mask_base_path is provided.
        - True  : use VAD masks if vad_mask_base_path is set; otherwise
                  fall back to energy-based removal automatically.
        - False : always use energy-based removal, even if masks are provided.

    use_edges : bool, optional  (default: False)
        Controls how energy-based silence removal handles interior pauses.
        Only applies when VAD masks are not in use.
        - False (default): remove all frames below the energy threshold,
                           including interior silent segments.
        - True : strip only leading and trailing silence; interior pauses
                 are kept. Useful for stimuli with natural mid-utterance gaps.
        See silence_removal.py → remove_silent_frames(edges_only=...) for details.

    use_dtw_path : bool, optional  (default: True)
        Whether to compute and apply DTW alignment paths before scoring.
        - True  (default): compute DTW paths from STM features (stm_idx
                           channels) and warp frames before metric computation.
                           More accurate but slower; requires linmdtw.
        - False : use identity alignment (no warping). Faster, but scores
                  will be less accurate for time-misaligned signal pairs.
        See dtw_alignment.py → stm_dtw() for the alignment implementation.
    """
    # ------------------------------------------------------------------
    # Log-mel spectrogram settings (fixed for the HurryII pipeline)
    # win_length : analysis window in ms  (25.6 ms → 256 samples at 10 kHz)
    # win_shift  : hop size in ms         (50% overlap)
    # freq_range : [low, high] Hz for mel filterbank
    # num_bands  : number of mel bands
    # band_factor: mel filterbank density scaling (1 = standard)
    # ------------------------------------------------------------------
    win_length  = 25.6
    win_shift   = win_length / 2
    freq_range  = [64, min(np.floor(FS / 2), 12000)]
    num_bands   = 130
    band_factor = 1
    r = 10  # numeric suffix used in output .mat filenames

    for alg in enhancement_algs:
        # Accumulate scores across all conditions for this algorithm
        scores_stgi  = {}
        scores_wstmi = {}
        scores_estoi = {}
        scores_stoi  = {}

        for noise in noise_types:
            for snr in snrs:
                rho_stgi  = []
                rho_wstmi = []
                rho_estoi = []
                rho_stoi  = []

                # Resolve path templates for this (alg, noise, snr) condition
                clean_dir = clean_base_path.format(noise=noise, snr=snr)
                deg_dir   = degraded_base_path.format(alg=alg, noise=noise, snr=snr)

                # Pair files by sorted order — both dirs must have the same count
                files_c = np.sort(glob.glob(os.path.join(clean_dir, "*.wav")))
                files_d = np.sort(glob.glob(os.path.join(deg_dir,   "*.wav")))

                temp_name = f"{alg}_{noise}_snr{snr}"
                print(f"Processing: {temp_name}")

                # ----------------------------------------------------------
                # Load VAD masks for this condition (if use_vad is enabled).
                # Each file has one line per utterance; each line is a
                # comma-separated sequence of 0/1 frame labels.
                # ----------------------------------------------------------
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
                        # ------------------------------------------------------
                        # Step 1: Load audio
                        # Clean: mono — take channel 0.
                        # Degraded: stereo — ch0 = processed, ch1 = noise signal.
                        # y_p = processed speech only (ch0)
                        # y_d = noisy mix (ch0 + ch1), used for intelligibility
                        # ------------------------------------------------------
                        y_c, fs_sig = sf.read(files_c[fi])
                        y_c = y_c[:, 0]
                        y_d_raw, _ = sf.read(files_d[fi], always_2d=True)
                        y_p = y_d_raw[:, 0]                   # processed channel
                        y_d = y_d_raw[:, 0] + y_d_raw[:, 1]  # noisy mix

                        # ------------------------------------------------------
                        # Step 2: Resample to the pipeline target rate (FS=10 kHz)
                        # FS is defined in constants.py
                        # ------------------------------------------------------
                        if fs_sig != FS:
                            y_c = librosa.resample(y_c, orig_sr=fs_sig, target_sr=FS)
                            y_d = librosa.resample(y_d, orig_sr=fs_sig, target_sr=FS)
                            y_p = librosa.resample(y_p, orig_sr=fs_sig, target_sr=FS)
                            fs_sig = FS

                        # ------------------------------------------------------
                        # Step 3: Silence removal
                        # _rsf holds shared kwargs passed to remove_silent_frames:
                        #   range_val : dB threshold below peak energy → silence
                        #               (DYN_RANGE = 40 dB, set in constants.py)
                        #   N         : frame length in samples (N_FRAME = 256)
                        #   K         : hop size = N // 2 (50% overlap)
                        #
                        # Two strategies, selected by use_vad / use_edges:
                        #
                        #   VAD mask  (use_vad=True, vad_mask_base_path set):
                        #     Applies a pre-computed binary frame mask directly.
                        #     See vad_mask_base_path parameter for file format.
                        #
                        #   Energy-based (use_vad=False or no mask path given):
                        #     Computes per-frame energy, removes frames below
                        #     threshold. If use_edges=True, only leading/trailing
                        #     silence is stripped (interior pauses are kept).
                        #
                        # Full options: see silence_removal.py → remove_silent_frames()
                        # ------------------------------------------------------
                        _rsf = dict(range_val=DYN_RANGE, N=N_FRAME, K=N_FRAME // 2)

                        if use_vad and lines_cm is not None:
                            maskcv = [int(v.strip()) for v in lines_cm[fi].strip().split(",")[:-1]]
                            maskdv = [int(v.strip()) for v in lines_dm[fi].strip().split(",")[:-1]]
                            y_c, _ = remove_silent_frames(y_c, y_c, vad_mask=maskcv, **_rsf)
                            y_d, y_p = remove_silent_frames(y_d, y_p, vad_mask=maskdv, **_rsf)
                        else:
                            y_c, _ = remove_silent_frames(y_c, y_c, edges_only=use_edges, **_rsf)
                            y_d, y_p = remove_silent_frames(y_d, y_p, edges_only=use_edges, **_rsf)

                        # ------------------------------------------------------
                        # Step 4: Log-mel spectrograms
                        # X_spec = clean reference
                        # Y_spec = degraded / noisy mix
                        # R_spec = processed speech only (used for wSTMI)
                        # Spectrogram parameters are fixed at the top of this
                        # function (win_length, win_shift, freq_range, num_bands).
                        # Implementation: si_utils.py → log_mel_spectrogram()
                        # ------------------------------------------------------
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

                        # ------------------------------------------------------
                        # Step 5: STM feature tensors  (shape: 11×4×bands×frames)
                        # Applies the spectro-temporal modulation filter bank.
                        # See features.py → get_segments_dtw()
                        # ------------------------------------------------------
                        X, Y, R = get_segments_dtw(X_spec, Y_spec, R_spec, fs_sig)

                        # ------------------------------------------------------
                        # Step 6: DTW alignment paths
                        # use_dtw_path=True  → compute paths from stm_idx channels
                        #   pth[0] = clean path (skipped here; clean=False)
                        #   pth[1] = degraded path
                        # use_dtw_path=False → identity alignment (pth = [])
                        #
                        # stm_idx selects which of the 44 STM channels (11×4
                        # spectral×temporal) to use. Default: (21, 22).
                        # See dtw_alignment.py → stm_dtw()
                        # ------------------------------------------------------
                        if use_dtw_path:
                            pth = stm_dtw(X, Y, R, fs_sig, idx=list(stm_idx), clean=False)
                            pth = [[], pth[1]]  # only the degraded path is used
                        else:
                            pth = []  # metrics fall back to identity alignment

                        # ------------------------------------------------------
                        # Step 7: Intelligibility metrics
                        # All metrics use the mean-frame averaging variants, which
                        # handle repeated DTW path positions more accurately.
                        # scores indices: [clean_estoi, clean_stoi, deg_estoi, deg_stoi]
                        # See metrics.py for non-mean variants and full details.
                        # ------------------------------------------------------

                        # eSTOI + STOI (mean-frame variant)
                        # scores[2] = eSTOI on degraded path
                        # scores[3] = STOI  on degraded path
                        scores = stoi_mean_both(y_c, y_d, pth, fs_sig)
                        rho_estoi.append(np.round(scores[2], 4))
                        rho_stoi.append(np.round(scores[3], 4))

                        # Mean-STGI: rho_d = score on degraded path
                        _, rho_d = fdtw_mean_pystgi(X, Y, pth)
                        rho_stgi.append(np.round(rho_d, 4))

                        # Mean-wSTMI: computed from wSTMI feature tensors
                        # Note: Y_spec is passed twice — wSTMI does not use
                        # a separate processed reference in this configuration.
                        X_hat, Y_hat, _ = get_segments_wstmi_dtw(X_spec, Y_spec, Y_spec, fs_sig)
                        _, rho_d_w = pywstmi_mean(X_hat, Y_hat, pth)
                        rho_wstmi.append(np.round(rho_d_w, 4))

                    except Exception as e:
                        print(f"  Skipping file {fi}: {e}")
                        continue

                scores_stgi[temp_name]  = rho_stgi
                scores_wstmi[temp_name] = rho_wstmi
                scores_estoi[temp_name] = rho_estoi
                scores_stoi[temp_name]  = rho_stoi

                # Save scores as MATLAB .mat files, one file per metric per algorithm.
                # Variable name inside the .mat matches the metric key (e.g. scores_stgi).
                for metric, data, subdir in [
                    ("stgi",  scores_stgi,  "stgi"),
                    ("wstmi", scores_wstmi, "wstmi"),
                    ("estoi", scores_estoi, "estoi"),
                    ("stoi",  scores_stoi,  "stoi"),
                ]:
                    out_dir  = os.path.join(output_base_path, subdir)
                    os.makedirs(out_dir, exist_ok=True)
                    mat_path = os.path.join(out_dir, f"{alg}_scores_{r}_dtw_dp.mat")
                    scipy.io.savemat(mat_path, {f"scores_{metric}": data})

                print(f"  {temp_name} done.")


# ===========================================================================
# Configuration — edit these to match your dataset, then run: python main.py
# ===========================================================================

ENHANCEMENT_ALGS = [
    "mod3", "mod6", "mod8", "mod9", "mod10",
    "mod13", "mod15", "mod16", "mod17", "mod20",
]

NOISE_TYPES = ["ssn", "cs"]
SNRS        = ["Lo", "Mid", "Hi"]

# Path template for clean reference audio:
#   one folder per noise/SNR combination, containing *.wav files
CLEAN_BASE = "/path/to/clean/mod20/{noise}/snr{snr}"

# Path template for degraded audio:
#   one folder per algorithm/noise/SNR combination
DEG_BASE = "/path/to/degraded/{alg}/{noise}/snr{snr}"

# Root directory where output .mat score files are saved
OUTPUT_BASE = "/path/to/output/sip_scores"

# Optional: path template for pre-computed VAD mask text files.
# Set to None to fall back to energy-based silence removal.
# Example: "/path/to/vad/{alg}/{noise}/snr{snr}/{role}.txt"
VAD_MASK_BASE = None

# STM channel indices used for DTW alignment (0-indexed out of 44 channels)
STM_IDX = (21, 22)


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    run_evaluation(
        enhancement_algs=ENHANCEMENT_ALGS,
        noise_types=NOISE_TYPES,
        snrs=SNRS,
        clean_base_path=CLEAN_BASE,
        degraded_base_path=DEG_BASE,
        output_base_path=OUTPUT_BASE,
        vad_mask_base_path=VAD_MASK_BASE,
        stm_idx=STM_IDX,
        use_vad=(VAD_MASK_BASE is not None),
        use_edges=False,
        use_dtw_path=True,
    )
