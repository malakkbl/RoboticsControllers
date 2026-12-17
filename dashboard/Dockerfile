FROM python:3.12-slim
WORKDIR /dashboard
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# The code itself is mounted from the project (docker-compose.yml), so editing it needs no rebuild.
CMD ["uvicorn", "server:app", "--app-dir", "/project/dashboard", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
