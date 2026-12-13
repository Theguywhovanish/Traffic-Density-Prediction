FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PIP_NO_CACHE_DIR=1
COPY requirements-option4.txt .
RUN pip install -r requirements-option4.txt
COPY src/traffic_density /app/src/traffic_density
COPY stack/option4/dashboard.html /app/stack/option4/dashboard.html
COPY stack/option4/station_names.csv /app/stack/option4/station_names.csv
CMD ["uvicorn", "traffic_density.option4.api:app", "--host", "0.0.0.0", "--port", "8000"]
