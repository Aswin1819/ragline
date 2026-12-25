FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 10001 ragline
# CPU-only torch keeps the image ~1.5GB smaller than the default CUDA wheel.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[all]"
COPY examples ./examples
# Writable state for the non-root user: index manifests and the model cache volume.
RUN mkdir -p /app/.ragline /app/bench/results /models && chown -R ragline:ragline /app/.ragline /models
USER ragline
EXPOSE 8107 3107
CMD ["ragline", "--help"]
