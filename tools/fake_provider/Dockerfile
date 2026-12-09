FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /srv
RUN pip install --no-cache-dir "fastapi==0.115.*" "uvicorn[standard]==0.32.*"
COPY main.py ./main.py
RUN useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 9000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9000"]
