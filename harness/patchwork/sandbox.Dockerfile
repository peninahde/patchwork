# Image for running the workspace's tests: Python + pytest, nothing else.
# Built once with network access; test containers then run with --network none.
FROM python:3.13-slim
RUN pip install --no-cache-dir "pytest>=8,<10"
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
