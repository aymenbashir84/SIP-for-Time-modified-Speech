# -----------------------------------------------------------------------
# HurryII SIP — Dockerfile
# -----------------------------------------------------------------------
# Build:  docker build -t hurryii-sip .
# Run:    docker run --rm \
#           -v /host/data:/data \
#           -v /host/output:/output \
#           hurryii-sip
#
# GPU (CUDA) note:
#   Replace the FROM line with a CUDA image and add --gpus all to docker run:
#   FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04
#   docker run --rm --gpus all -v ...
# -----------------------------------------------------------------------

# Python 3.11 — linmdtw 0.1.7 is incompatible with 3.13
FROM python:3.11-slim

# -----------------------------------------------------------------------
# System dependencies
# -----------------------------------------------------------------------
# gcc / g++  : needed to compile Cython extensions (linmdtw)
# libsndfile : needed by soundfile for audio I/O
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------
# Working directory
# -----------------------------------------------------------------------
WORKDIR /app

# -----------------------------------------------------------------------
# Python dependencies
# -----------------------------------------------------------------------
COPY requirements.txt .

# Step 1: pin Cython to 0.x — linmdtw 0.1.7 uses old Cython syntax that
#         broke in Cython 3.x (numpy typed memoryview API changed).
#         Also pre-install numpy so its headers (numpy.pxd) are available
#         when linmdtw's .pyx files are compiled in step 2.
RUN pip install --no-cache-dir "Cython<3" setuptools wheel numpy

# Step 2: install everything else with build isolation disabled so the
#         subprocess picks up the Cython and numpy installed above.
RUN pip install --no-cache-dir --no-build-isolation -r requirements.txt

# -----------------------------------------------------------------------
# Project-local modules (si_utils, utils)
# -----------------------------------------------------------------------
# Project-local modules (single .py files)
COPY si_utils.py .
COPY utils.py .

# -----------------------------------------------------------------------
# Application code
# -----------------------------------------------------------------------
COPY constants.py \
     utils_helpers.py \
     dtw_helpers.py \
     silence_removal.py \
     features.py \
     dtw_alignment.py \
     metrics.py \
     main.py \
     ./

# -----------------------------------------------------------------------
# Data and output volumes
# -----------------------------------------------------------------------
# Mount your dataset and output directory at runtime using -v flags.
# The paths below match the defaults in main.py — adjust as needed.
VOLUME ["/