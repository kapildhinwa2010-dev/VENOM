# venomlayer:latest (#99 of the 100-feature plan).
#
# VENOM itself has ZERO required dependencies (the honesty contract: the
# middle layer installs and runs with none of the siblings). This image
# therefore ships the base tool surface; torch/transformers is opt-in via
# the `full` target for hosts that want self-read + surgery locally.
#
# What it is: a reproducible environment for the stdio MCP server and CLI.
# What it is NOT: a model image - no weights are bundled, no HF cache
# pre-warmed; the host model is mounted/volume-provided at run time.

FROM python:3.11-slim AS base

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY venom ./venom
RUN pip install --no-cache-dir .

FROM base AS full
RUN pip install --no-cache-dir ".[torch]"

FROM base
EXPOSE 8765
# stdio MCP server is the default; `docker run venomlayer ws` serves the
# localhost-only WebSocket transport.
ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "venom.server"]
