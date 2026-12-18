# train-torch: one image for linux/arm64 and linux/amd64. Pulled by digest only (M4-D1); the digest a machine may
# run comes from the release list signed with the release key (M8), never from an order.
#
# How it runs (the program's job, R5.5): as this image's non-root user, read-only root, a tmpfs on /tmp (noexec,
# as Docker makes it), a second tmpfs on /var/cache/triton mounted exec (Triton loads the launcher it compiles
# from there, and nothing else lives there), no network, no extra capabilities, no Docker socket, the base, data
# and output folders mounted, and the GPU:
#   --read-only --tmpfs /tmp --tmpfs /var/cache/triton:exec,mode=1777 --network none --cap-drop ALL
#   --security-opt no-new-privileges --gpus all
#
#   docker buildx build --platform linux/arm64,linux/amd64 -f package/Dockerfile .   (from engines/train-torch)

# python:3.12-slim-bookworm, multi-arch index, pinned 2026-12-19.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Triton (used by PyTorch and by some models' kernels) compiles a small launcher at run time and needs a C
# compiler; it is the only system package added.
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -r /var/lib/apt/lists/*

# Every package and every dependency is pinned by hash; nothing else can be installed (--require-hashes).
COPY requirements-aarch64.lock requirements-x86_64.lock /tmp/locks/
RUN pip install --no-deps --require-hashes -r "/tmp/locks/requirements-$(uname -m).lock" \
 && rm -r /tmp/locks \
 && mkdir -p -m 1777 /var/cache/triton \
 && useradd --uid 10001 --user-group --no-create-home --home-dir /tmp --shell /usr/sbin/nologin pack

COPY train_torch /opt/train-torch/train_torch

USER 10001:10001
WORKDIR /tmp
ENV PYTHONPATH=/opt/train-torch \
    HOME=/tmp \
    HF_HOME=/tmp/hf \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    HF_HUB_OFFLINE=1 \
    USE_HUB_KERNELS=NO \
    TRITON_CACHE_DIR=/var/cache/triton
ENTRYPOINT ["python", "-m", "train_torch"]
