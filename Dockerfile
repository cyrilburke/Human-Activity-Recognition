# Hosted live demo (motion-lab.fly.dev): the live server and the LSTM pair only.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# CPU-only PyTorch: the default Linux build pulls in GPU libraries worth several GB.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-live.txt .
RUN pip install --no-cache-dir -r requirements-live.txt

COPY src/ src/
COPY configs/damian-lstm/live/ configs/damian-lstm/live/
COPY models/live/ models/live/

# Run as a regular user, not root.
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8080
CMD ["sh", "-c", "python -m src.sensor_logger_live --host 0.0.0.0 --port 8080 --public-url \"$PUBLIC_URL\" --ensemble-config configs/damian-lstm/live/lstm_finalist_soft_hosted.yaml --debug-dir ''"]
