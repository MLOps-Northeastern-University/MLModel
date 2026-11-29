# The inference engine's image (Model_Pipeline/serving/): scoring only, no training libraries.
# Built from the repo root, since it runs both pipelines' code:
#
#   docker build -f Model_Pipeline/serving/Dockerfile -t engine .
#
# Dockerfile.dockerignore, next to this file, lets in only what the engine runs; the rest of the
# repo (data, runs, virtualenvs) never reaches the build. CPU only: Cloud Run has no GPU here, and
# scoring an hour is small.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app/Model_Pipeline

# The libraries first and the code after, so a code change reuses the slow install layer.
# torch first, from PyTorch's own CPU index; requirements.txt names the same version, which pip
# then counts as installed, so the small CPU build stays (PyPI's would bring CUDA).
COPY Model_Pipeline/serving/requirements.txt serving/requirements.txt
RUN pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r serving/requirements.txt

# The model pipeline's package (load a saved model, predict) and the engine, then the data
# pipeline's sensor code and the config it cuts windows with: serving/windows.py looks for them in
# /app/Data_Pipeline, the folder next to this one, as in the repo.
COPY Model_Pipeline/model_pipeline ./model_pipeline
COPY Model_Pipeline/serving ./serving
COPY Data_Pipeline/data_pipeline /app/Data_Pipeline/data_pipeline
COPY Data_Pipeline/config/pipeline.yaml /app/Data_Pipeline/config/pipeline.yaml

# Not root. It writes only under ENGINE_CACHE_DIR (bundles, harnet10, the feature cache).
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin engine
USER engine

# The commit the image was built from (CI passes it), for the logs.
ARG GIT_COMMIT=""
ENV GIT_COMMIT=${GIT_COMMIT} \
    ENGINE_CACHE_DIR=/tmp/engine \
    PORT=8080

EXPOSE 8080
CMD ["python", "-m", "serving"]
