FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1     YOLO_CONFIG_DIR=/srv/data/ultralytics HF_HOME=/srv/data/huggingface     YOLO_AUTOINSTALL=false
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0     && rm -rf /var/lib/apt/lists/*     && useradd --uid 10001 --create-home visionquery
COPY pyproject.toml LICENSE ./
COPY visionquery ./visionquery
RUN pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu     && pip install '.[vision,semantic,openvino,onnx,ui]'
COPY configs ./configs
COPY frontend ./frontend
COPY scripts ./scripts
COPY benchmarks ./benchmarks
RUN mkdir -p data/ultralytics models && chown -R visionquery:visionquery /srv
USER visionquery
EXPOSE 8000 8501
CMD ["uvicorn", "visionquery.api:app", "--host", "0.0.0.0", "--port", "8000"]
