FROM python:3.12-slim
LABEL org.opencontainers.image.source="https://github.com/KirillMulygin/hw1-mops-kirill-mulygin"

ARG MODEL_VERSION=1.0.0
ENV MODEL_VERSION=${MODEL_VERSION}
LABEL org.opencontainers.image.version=${MODEL_VERSION}

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY models/model.onnx models/model.onnx

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]