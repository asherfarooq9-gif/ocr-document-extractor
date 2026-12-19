FROM python:3.12-slim

# tesseract binary + English data; libgl-free OpenCV wheel is used (opencv-python-headless)
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

USER app
ENV PYTHONUNBUFFERED=1 OMP_THREAD_LIMIT=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "--factory", "ocr_extractor.api:app_factory", "--host", "0.0.0.0", "--port", "8000"]
