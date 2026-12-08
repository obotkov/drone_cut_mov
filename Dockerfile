# CUDA 12.8+ нужна для RTX 50xx (Blackwell). Сам CUDA toolkit внутри не нужен:
# ffmpeg подгружает libcuda / libnvidia-encode, которые пробрасывает
# NVIDIA Container Toolkit с хоста (драйвер 570+).
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DRIVER_CAPABILITIES=compute,video,utility \
    PYTHONUNBUFFERED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir -r requirements.txt
# Нейросети (CLIP, YOLO) — по желанию: docker compose build --build-arg WITH_MODELS=1
ARG WITH_MODELS=0
COPY requirements-models.txt .
RUN if [ "$WITH_MODELS" = "1" ]; then /venv/bin/pip install --no-cache-dir -r requirements-models.txt; fi
ENV PATH=/venv/bin:$PATH

COPY app ./app
COPY web ./web
COPY luts ./luts

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
