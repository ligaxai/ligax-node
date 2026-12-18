# syntax=docker/dockerfile:1
# The Linux serve-llamacpp pack (engine/SPEC.md: a Linux pack is an image by digest). Built from a
# context made by package.sh, so llama.cpp's binaries are the ones checked against PINNED.
#
#   docker build --build-arg BASE_IMAGE=ubuntu:24.04@sha256:<digest> -t <repo>:<tag> <context>
#
# BASE_IMAGE has no default on purpose: the release workflow pins it by digest, and an unpinned
# base would make the image's digest mean nothing. The CUDA build needs no CUDA image: llama.cpp's
# cudart archive brings the runtime, and the NVIDIA container toolkit mounts the driver.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
# What llama-server needs from the system (its ELF DT_NEEDED, b13368); the rest sits beside it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libssl3t64 libstdc++6 \
 && rm -rf /var/lib/apt/lists/*
COPY serve-llamacpp/ /opt/serve-llamacpp/
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 65532:65532
ENTRYPOINT ["/opt/serve-llamacpp/serve-llamacpp"]
