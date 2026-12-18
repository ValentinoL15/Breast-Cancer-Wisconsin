# Se construye desde la raíz del proyecto, porque la API usa archivos de docker/:
#   docker build -f api/Dockerfile -t cancer-mama-api .
FROM python:3.14-slim

WORKDIR /app

COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Misma estructura de carpetas que en el proyecto
COPY docker/inferencia.py docker/modelo.joblib docker/tumores_ejemplo.csv docker/
COPY api/main.py api/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
