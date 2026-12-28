#!/bin/bash
# Create the conda environment from environment.yml, which installs fbc, the MuJoCo 4.1 port of
# fetch-block-construction, from https://github.com/ugadiarov-la-phystech-edu/fbc (branch master),
# and install this package into it in editable mode.
#
# To work on fbc itself, set FBC_DIR to a checkout of it: fbc is then installed from there, in
# editable mode, in place of the copy from GitHub.

CONDA_ENV_NAME=$(head -1 ./environment.yml | cut -f2 -d' ')

if [ -n "$FBC_DIR" ] && [ ! -f "$FBC_DIR/setup.py" ]; then
    echo "fbc not found in FBC_DIR=$FBC_DIR."
    exit 1
fi

# Source conda.
CONDA_DIR="$(conda info --base)"
source "${CONDA_DIR}/etc/profile.d/conda.sh"

# Deactivate environment to be created, if it is active.
ACTIVE_ENV_NAME="$(basename ${CONDA_PREFIX})"
if [ "${CONDA_ENV_NAME}" = "${ACTIVE_ENV_NAME}" ]; then
    conda deactivate
fi

# Remove existing version of this environment.
conda remove -y -n "${CONDA_ENV_NAME}" --all

# Create environment from YAML.
conda env create -f ./environment.yml
if [ $? -ne 0 ]; then
    echo "Failed to create $CONDA_ENV_NAME conda environment."
    exit 1
fi

# Activate environment.
conda activate "${CONDA_ENV_NAME}"
if [ $? -ne 0 ]; then
    echo "Failed to activate $CONDA_ENV_NAME conda environment."
    exit 1
fi

# Install the Python package, and fbc from its checkout if FBC_DIR is set.
if [ -n "$FBC_DIR" ]; then
    pip install -e "$FBC_DIR"
fi
pip install -e .
