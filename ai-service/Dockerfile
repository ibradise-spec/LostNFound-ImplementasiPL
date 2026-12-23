FROM python:3.10-slim

WORKDIR /app

# Dependensi sistem untuk OpenCV dan MIM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

# 1. Install FastAPI, OpenCV, dan kunci NumPy < 2.0 agar kompatibel dengan PyTorch 2.1 & MMCV
RUN pip install --no-cache-dir --default-timeout=300 --upgrade pip && \
    pip install --no-cache-dir --default-timeout=300 \
    "numpy<2.0" \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    opencv-python-headless

# 2. Install PyTorch 2.1.2 CPU
RUN pip install --no-cache-dir --default-timeout=300 \
    torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cpu

# 3. Install OpenMMLab dari prebuilt wheel linux/amd64
RUN pip install --no-cache-dir --default-timeout=300 -U openmim && \
    mim install "mmengine>=0.10.3" && \
    mim install "mmcv==2.1.0" -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html && \
    mim install "mmdet>=3.3.0"

# 4. Pre-download bobot model RTMDet-Ins-S ke dalam image
RUN mkdir -p /app/weights && \
    mim download mmdet --config rtmdet-ins_s_8xb32-300e_coco --dest /app/weights


RUN pip install --no-cache-dir "numpy==1.26.4"
COPY ./app /app/app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]