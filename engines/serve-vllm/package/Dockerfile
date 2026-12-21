# serve-vllm: one image for linux/amd64 and linux/arm64 (a DGX Spark). Pulled by digest only (M4-D1); the digest a
# machine may run comes from the release list signed with the release key (M8), never from an order.
#
# How it runs (the program's job, R5.5): as this image's non-root user, read-only root, no network, no extra
# capabilities, no Docker socket; a tmpfs on /tmp (noexec) and one on /var/cache/triton mounted exec, where vLLM,
# Triton and Inductor keep the kernels they compile; 2 GB of shared memory for vLLM's processes; the base and each
# adapter mounted read-only and the socket's folder read-write; the GPU. It answers on the Unix socket the program
# names, so it needs no port:
#   --read-only --tmpfs /tmp --tmpfs /var/cache/triton:exec,mode=1777,size=4g --shm-size 2g --network none
#   --cap-drop ALL --security-opt no-new-privileges --gpus all
#
#   docker buildx build --platform linux/amd64,linux/arm64 -f package/Dockerfile .   (from engines/serve-vllm)

# vllm/vllm-openai:v0.35.0, multi-arch index, pinned 2026-12-21. 0.35.0 is the minimum (R5.4): see PINNED.
FROM vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

RUN mkdir -p -m 1777 /var/cache/triton \
 && (getent passwd 10001 >/dev/null || useradd --uid 10001 --user-group --no-create-home --home-dir /tmp \
      --shell /usr/sbin/nologin pack)

# Only the standard library: the image's own Python and vLLM do the rest.
COPY serve_vllm /opt/serve-vllm/serve_vllm

USER 10001:10001
WORKDIR /tmp
ENV PYTHONPATH=/opt/serve-vllm \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    LIGAX_EXEC_CACHE=/var/cache/triton
ENTRYPOINT ["python3", "-B", "-m", "serve_vllm"]
