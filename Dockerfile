FROM python:3.11-bookworm

WORKDIR /app

COPY requirements.txt .

RUN pip install -r requirements.txt

COPY webserver.py .

EXPOSE 8000

CMD ["uvicorn", "webserver:app", "--host", "0.0.0.0", "--port", "8000"]