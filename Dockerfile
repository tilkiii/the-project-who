# who?? Cognitive Digital Twin & Behavioral Modeling Framework
FROM python:3.11-slim

# Prevent interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy package metadata and source code for installation
COPY pyproject.toml README.md main.py ./
COPY src/ ./src/
COPY profiles/ ./profiles/

# Install project and optional storage/harvester drivers (ChromaDB, Neo4j, scholarly, yt-dlp)
RUN pip install --no-cache-dir --upgrade pip wheel setuptools && \
    pip install --no-cache-dir -e ".[full]"

# Healthcheck to verify system integrity and diagnostic readiness
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD who-twin doctor || exit 1

# Default command: launch who-twin MCP server over stdio for AI agents
ENTRYPOINT ["who-twin"]
CMD ["mcp"]
