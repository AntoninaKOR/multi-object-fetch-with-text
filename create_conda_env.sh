#!/bin/bash
# Create the conda environment from environment.yml and install into it the MuJoCo 4.1
# port of fetch-block-construction and this package (both in editable mode).
#
# The port of fetch-block-construction is not on GitHub: FBC_DIR names its checkout
# (default: ../fetch-block-construction).

CONDA_ENV_NAME=$(head -1 ./environment.yml | cut -f2 -d' ')
FBC_DIR="${FBC_DIR:-../fetch-block-construction}"

if [ ! -f "$FBC_DIR/setup.py" ]; then
    echo "fetch-block-construction not found in $FBC_DIR. Set FBC_DIR to its checkout."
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

# Install fetch-block-construction and the Python package.
pip install -e "$FBC_DIR"
pip install -e .
