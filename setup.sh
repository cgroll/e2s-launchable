#!/bin/bash
set -e

echo "=== 1. Installing System Build Dependencies & CUDA 13.0 ==="
sudo apt-get update

# Install explicitly matched gcc-12 and g++-12
sudo apt-get install -y build-essential gcc-12 g++-12 git wget curl libgeos-dev libproj-dev proj-bin

# Move to home directory to ensure write permissions for temporary downloads
cd ~

# Install official NVIDIA CUDA 13.0 Toolkit to match PyTorch cu130
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-13-0

# Force system to use the matching version 12 compilers
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 100
sudo update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 100

echo "=== 2. Installing uv Package Manager ==="
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "=== 3. Setting Up Workspace & Virtual Environment ==="
rm -rf ~/earth2studio-project
mkdir -p ~/earth2studio-project && cd ~/earth2studio-project

# Initialize project and create a local .venv using Python 3.12
uv init --python=3.12 .
uv venv --python=3.12
export VIRTUAL_ENV="$HOME/earth2studio-project/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"

echo "=== 4. Pre-installing PyTorch & Build Tools ==="
uv pip install torch torchvision setuptools hatchling ninja

echo "=== 5. Setting CUDA & Build Environment Variables ==="
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++

# Set to 1 to force PyTorch CUDA operators to compile for GPU inference
export FORCE_CUDA_EXTENSION=1 

echo "=== 6. Installing FCN3 & Makani Required Dependencies ==="
# Pre-installing the dependency stack
uv pip install nvidia-physicsnemo ruamel.yaml einops wandb h5py netCDF4 moviepy timm imageio more-itertools

echo "=== 7. Installing torch-harmonics & makani ==="
uv pip install --no-build-isolation "torch-harmonics @ git+https://github.com/NVIDIA/torch-harmonics.git@a632ca748a12bd9f74dbc1e00653317810991f74"
uv pip install --no-build-isolation --no-deps "makani @ git+https://github.com/NVIDIA/makani.git"

echo "=== 8. Installing Earth2Studio ==="
uv pip install --no-build-isolation "earth2studio @ git+https://github.com/NVIDIA/earth2studio.git"

echo "=== 9. Installing Analysis Tools & Registering Jupyter Kernel ==="
# Activate the virtual environment explicitly for this step
source $VIRTUAL_ENV/bin/activate

# Install visualization tools and the kernel bridge
uv pip install matplotlib xarray zarr ipykernel cartopy

# Register the environment as a recognizable Jupyter kernel for the Brev instance
python -m ipykernel install --user --name=earth2studio --display-name "Python (Earth2Studio)"

echo "=== 10. Persisting Environment Variables ==="
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
echo 'export CUDA_HOME=/usr/local/cuda-13.0' >> ~/.bashrc
echo 'export PATH="$CUDA_HOME/bin:$PATH"' >> ~/.bashrc
echo 'export EARTH2STUDIO_CACHE="$HOME/.cache/earth2studio"' >> ~/.bashrc
echo 'export EARTH2STUDIO_MODEL_CACHE="$HOME/.cache/earth2studio/models"' >> ~/.bashrc

echo "=== Setup Completed Successfully! ==="
echo "Refresh your Brev browser tab, and 'Python (Earth2Studio)' will be available in the kernel dropdown."