FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-devel@sha256:976e46afb65d637e3aa5214a326370bbd2fd6348545eee1b51fb85dc52c684cc

RUN pip install --no-cache-dir --break-system-packages ninja==1.11.1.4 pytest==8.4.1 pytest-json-ctrf==0.3.5 \
    && (id -u runner >/dev/null 2>&1 || useradd -m -s /bin/bash runner)

WORKDIR /workspace

COPY . /tests/
RUN chmod 700 /tests && chmod +x /tests/test.sh
