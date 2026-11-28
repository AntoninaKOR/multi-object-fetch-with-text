#!/bin/bash

CONDA_ENV_NAME=$(head -1 ./environment.yml | cut -f2 -d' ')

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

# Remove existing version of fetch-block-construction package.
rm -rf ./src/fetch-block-construction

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

# Install the Python package.
pip install -e .
