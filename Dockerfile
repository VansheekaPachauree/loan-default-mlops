FROM python:3.12-slim

WORKDIR /app

COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src/ /app/src/
COPY models/ /app/models/

EXPOSE 8000

CMD ["uvicorn", "loan_default.serve_api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]