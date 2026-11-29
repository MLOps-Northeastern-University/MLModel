"""Run the engine: python -m serving (uvicorn on $PORT, 8080 by default, as Cloud Run sets it).

One worker process: the model, harnet10 and the kept hours are loaded once and shared by its
threads; Cloud Run adds instances for more load. Logs are JSON lines on stdout for Cloud Logging
unless MODEL_LOG_FORMAT says otherwise.
"""

import os

import uvicorn

from model_pipeline.utils.logging_setup import configure_logging


def main() -> None:
    os.environ.setdefault("MODEL_LOG_FORMAT", "json")
    # No log file: Cloud Run's disk is memory, and Cloud Logging already keeps stdout.
    os.environ.setdefault("MODEL_LOG_FILE", "0")
    configure_logging()
    uvicorn.run("serving.app:create_app", factory=True, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")),
                workers=1, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
