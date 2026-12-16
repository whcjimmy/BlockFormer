# BlockFormer build/run environment (CPU, HEaaN 0.2.0 + Intel HEXL)
# For GPU, change the image name below to a HEaaN image with GPU support.
FROM cryptolabinc/heaan:0.2.0-x86_64-hexl-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    OMP_PROC_BIND=false

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        cmake make g++ python3 python3-pip python3-dev ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Python side: model export, plaintext reference of the HE-friendly student,
# tokenizer / GLUE data for end-to-end accuracy checks.
RUN pip3 install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1 && \
    pip3 install "numpy<2" transformers==4.41.2 datasets==2.19.2

WORKDIR /app
CMD ["bash"]
