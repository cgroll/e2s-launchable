FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# === 1. System build deps & CUDA 13.0 toolkit ===
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential gcc-12 g++-12 git wget curl ca-certificates \
        libgeos-dev libproj-dev proj-bin && \
    update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 100 && \
    update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 100 && \
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    rm cuda-keyring_1.1-1_all.deb && \
    apt-get update && \
    apt-get install -y --no-install-recommends cuda-toolkit-13-0 && \
    rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda-13.0
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV CC=/usr/bin/gcc
ENV CXX=/usr/bin/g++
# Force PyTorch CUDA extensions (torch-harmonics/makani) to compile for GPU inference
ENV FORCE_CUDA_EXTENSION=1

# === 2. uv package manager ===
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# === 3. Workspace & virtual environment ===
WORKDIR /root/earth2studio-project
RUN uv init --python=3.12 . && uv venv --python=3.12
ENV VIRTUAL_ENV="/root/earth2studio-project/.venv"
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

# === 4. PyTorch & build tools ===
RUN uv pip install torch torchvision setuptools hatchling ninja

# No GPU is present at build time, so torch's cpp_extension can't auto-detect
# arch flags (it crashes with IndexError otherwise). FCN3 needs more VRAM than
# T4/L4/A10 offer, so only target the GPUs actually worth running it on:
# A100 and H100. (Note: this means the image won't run on smaller GPUs at all
# -- the embedded PTX only JIT-forward-compiles to newer archs, not older ones.)
ENV TORCH_CUDA_ARCH_LIST="8.0;9.0"

# Each nvcc invocation compiling these templated kernels for 5 archs is
# memory-hungry; ninja defaults to one job per CPU core, which OOMs on
# machines with many cores but limited RAM. Cap parallelism explicitly.
ENV MAX_JOBS=1

# === 5. FCN3 & Makani required dependencies ===
RUN uv pip install nvidia-physicsnemo ruamel.yaml einops wandb h5py netCDF4 moviepy timm imageio more-itertools

# === 6. torch-harmonics & makani ===
RUN uv pip install --no-build-isolation \
    "torch-harmonics @ git+https://github.com/NVIDIA/torch-harmonics.git@a632ca748a12bd9f74dbc1e00653317810991f74"
RUN uv pip install --no-build-isolation --no-deps \
    "makani @ git+https://github.com/NVIDIA/makani.git"

# === 7. Earth2Studio ===
RUN uv pip install --no-build-isolation "earth2studio @ git+https://github.com/NVIDIA/earth2studio.git"

# === 8. Analysis tools & Jupyter kernel ===
RUN uv pip install matplotlib xarray zarr ipykernel jupyterlab cartopy && \
    python -m ipykernel install --user --name=earth2studio --display-name "Python (Earth2Studio)"

ENV EARTH2STUDIO_CACHE=/root/.cache/earth2studio
ENV EARTH2STUDIO_MODEL_CACHE=/root/.cache/earth2studio/models

WORKDIR /root/earth2studio-project
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--ServerApp.token=", "--ServerApp.password="]
