# CPU image for the API (and the review UI). Build after training so the model folder exists:
#   docker build -t invoiceguard .
#   docker run -p 8000:8000 invoiceguard                                   # API at http://localhost:8000/docs
#   docker run -p 8501:8501 invoiceguard streamlit run src/invoiceguard/ui/app.py --server.address 0.0.0.0
FROM python:3.11-slim

# libgl/libglib for OpenCV; DejaVu fonts for the synthetic-invoice renderer on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# CPU-only PyTorch keeps the image small; expect several seconds per page for OCR + LayoutLMv3 on CPU
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir .
COPY models/layoutlmv3-invoice ./models/layoutlmv3-invoice

ENV MODEL_DIR=/app/models/layoutlmv3-invoice DATABASE_PATH=/app/data/invoiceguard.db
RUN mkdir -p /app/data
EXPOSE 8000 8501
CMD ["uvicorn", "invoiceguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
