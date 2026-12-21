FROM python:3.11-slim

WORKDIR /app

# Exporter нужны только prometheus_client и stdlib: он читает готовые
# JSON-отчёты этапов 1-4 и циклически отдаёт их батч за батчем.
COPY exporter/requirements-exporter.txt .
RUN pip install --no-cache-dir -r requirements-exporter.txt

COPY src/05_exporter.py src/
COPY reports/metrics.json reports/batches_summary.json reports/drift_results.json reports/batch_metrics.json reports/

EXPOSE 8000
CMD ["python", "-u", "src/05_exporter.py"]
