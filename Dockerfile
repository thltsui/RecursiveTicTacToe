FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

# Install uv for fast dependency installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Install CPU-only PyTorch (avoids multi-GB NVIDIA CUDA libraries in a CPU web container)
# followed by the lightweight runtime/web dependencies.
RUN uv pip install --system --no-cache \
      --index-url https://download.pytorch.org/whl/cpu \
      "torch>=2.0.0" \
    && uv pip install --system --no-cache \
      "numpy>=1.24.0" \
      "flask>=3.0.0" \
      "flask-cors>=4.0.0" \
      "flask-socketio>=5.3.6" \
      "cachetools>=5.3.0" \
      "eventlet>=0.33.3" \
      "redis>=5.0.0" \
      "gunicorn>=21.2.0"

# Copy source files
COPY 01_game/ ./01_game/
COPY 02_network/ ./02_network/
COPY 03_mcts/ ./03_mcts/
COPY transformer/ ./transformer/
COPY web_app/ ./web_app/

# .dockerignore / .gcloudignore admit only promoted deployment checkpoints.
# The web loader prefers transformer_best.pt and retains best_ever_model.pt as rollback.
COPY checkpoints/ ./checkpoints/

EXPOSE 8080

# Run the Flask-SocketIO app using its built-in eventlet WSGI server
# (binds $PORT on 0.0.0.0 in Cloud Run, or port 5001 locally/Fly.io).
CMD ["python", "web_app/app.py"]
