FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY inferencia.py modelo.joblib ./

ENTRYPOINT ["python", "inferencia.py"]
