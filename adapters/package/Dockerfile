# syntax=docker/dockerfile:1
# ligax-adapters: the converter image for Wedge's converter job (lane 1 runs it on Cloud Run, linux/amd64).
# CPU only: the check runs a base up to 8B in bfloat16 within 32 GiB (R6a.4). Pulled by digest.
#
# How it runs: as this image's non-root user, no network, the base snapshot and the adapter mounted read-only,
# one empty folder to write in:
#   ligax-adapters convert --from mlx-lora --to peft-safetensors --in /in --out /work/out --base /base
#
#   docker buildx build --platform linux/amd64 -f package/Dockerfile .   (from adapters/)

# python:3.12-slim-bookworm, multi-arch index, pinned 2026-12-19 (the same as train-torch's).
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS llama
# llama.cpp's converter from the build serve-llamacpp runs (engines/serve-llamacpp/PINNED), checked by commit.
ARG LLAMA_CPP_TAG=b13368
ARG LLAMA_CPP_COMMIT=7b923e60af99239b876f33c192b736623ab573cf
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && git clone --quiet --depth 1 --branch "$LLAMA_CPP_TAG" https://github.com/ggml-org/llama.cpp /src \
 && test "$(git -C /src rev-parse HEAD)" = "$LLAMA_CPP_COMMIT" \
 && mkdir /llama.cpp \
 && cp -r /src/convert_lora_to_gguf.py /src/convert_hf_to_gguf.py /src/conversion /src/gguf-py /src/LICENSE /llama.cpp/

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Every package and every dependency is pinned by hash; nothing else can be installed (--require-hashes). The CPU
# build of PyTorch (torch==…+cpu) is only on PyTorch's own index; its hash is in the lock like every other.
COPY requirements-x86_64.lock /tmp/requirements.lock
RUN pip install --no-deps --require-hashes --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu \
      -r /tmp/requirements.lock \
 && rm /tmp/requirements.lock \
 && useradd --uid 10001 --user-group --no-create-home --home-dir /tmp --shell /usr/sbin/nologin convert

COPY --from=llama /llama.cpp /opt/llama.cpp
COPY ligax_adapters /opt/ligax-adapters/ligax_adapters

USER 10001:10001
WORKDIR /tmp
ENV PYTHONPATH=/opt/ligax-adapters \
    HOME=/tmp \
    HF_HOME=/tmp/hf \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    USE_HUB_KERNELS=NO \
    LIGAX_LLAMA_CPP_DIR=/opt/llama.cpp
# -P: the working folder is not on the import path; -s: no user site.
ENTRYPOINT ["python", "-P", "-s", "-m", "ligax_adapters"]
