FROM nvidia/cuda:11.3.1-devel-ubuntu20.04

RUN apt-get update && apt-get install wget -yq
RUN apt-get install build-essential g++ gcc ninja-build -y
ENV DEBIAN_FRONTEND noninteractive
RUN apt-get install libgl1-mesa-glx libglib2.0-0 -y
RUN apt-get install openmpi-bin openmpi-common libopenmpi-dev libgtk2.0-dev git -y

# Build the CUDA ops even if no GPU is visible, and let mpirun (torchpack) run as root
ENV FORCE_CUDA=1
ENV OMPI_ALLOW_RUN_AS_ROOT=1
ENV OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# Install miniforge
ENV CONDA_DIR /opt/conda
RUN wget --quiet https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O ~/miniforge.sh && \
     /bin/bash ~/miniforge.sh -b -p /opt/conda
# Put the bevfusion env in path so pip/python use it without conda activate
ENV PATH=$CONDA_DIR/envs/bevfusion/bin:$CONDA_DIR/bin:$PATH
RUN conda create -y -n bevfusion python=3.8
RUN pip install setuptools==59.5.0 wheel
RUN pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
RUN pip install numpy==1.23.5
RUN pip install Pillow==8.4.0
RUN pip install tqdm
RUN pip install torchpack
RUN pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
RUN pip install mmdet==2.20.0
RUN pip install nuscenes-devkit
RUN pip install --no-build-isolation mpi4py==3.0.3
RUN pip install numba==0.56.4
RUN pip install "protobuf<4"

# The repo imports flash_attn.FlashMHA but never uses it, so stub it to keep imports working
RUN SP=$(python -c "import site;print(site.getsitepackages()[0])") && \
    mkdir -p $SP/flash_attn && touch $SP/flash_attn/__init__.py && \
    printf 'class FlashMHA:\n    pass\n' > $SP/flash_attn/flash_attention.py
