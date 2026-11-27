FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-devel@sha256:976e46afb65d637e3aa5214a326370bbd2fd6348545eee1b51fb85dc52c684cc

RUN pip install --no-cache-dir --break-system-packages ninja==1.11.1.4 && \
    useradd -m -s /bin/bash agent && \
    mkdir -p /workspace/submission && \
    chown -R agent:agent /workspace

COPY --chown=agent:agent workspace/ /workspace/

USER agent
WORKDIR /workspace
