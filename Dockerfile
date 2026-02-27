# ============================================================
# EKI - Enterprise Knowledge Intelligence
# Multi-stage Docker build
#
# KEY CONCEPT — Multi-stage builds:
#   Stage 1 (builder): Install all dependencies into a venv
#   Stage 2 (runtime): Copy only the venv + app code, not build tools
#   Result: Small final image (~200MB vs ~800MB single-stage)
# ============================================================

# ── Stage 1: Builder ──────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build tools needed to compile C extensions (psycopg2, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker layer cache — only reinstalls if requirements.txt changes)
COPY requirements.txt .

# Create venv and install all dependencies
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt


# ── Stage 2: Runtime ──────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

# Only runtime system deps (libpq for psycopg2)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy venv from builder stage (no gcc needed at runtime)
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY . .

# Create data directories inside container
RUN mkdir -p data/uploads data/faiss

# Non-root user for security (never run as root in production)
RUN useradd --no-create-home --shell /bin/false ekiuser && \
    chown -R ekiuser:ekiuser /app
USER ekiuser

# Expose the port uvicorn will listen on
EXPOSE 8000

# Health check — Docker will restart the container if this fails
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start the app
# --workers 2: 2 async worker processes (tune based on CPU cores)
# --host 0.0.0.0: listen on all interfaces (needed inside Docker)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
