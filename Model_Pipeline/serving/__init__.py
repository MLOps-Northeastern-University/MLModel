"""The inference engine: scores patients' hours with the model the registry marks active.

Owner: P2 (the deployment plan's component A, the scoring service).

A private Cloud Run service. The Backend asks it to score a patient's hours; it builds the inputs
the active model needs, the way the pipelines built them for training, and returns the scores.
It knows no model family: each saved model says what it needs and how it predicts, so a new
release, of any family, is picked up from the registry with no change or redeploy here.

    settings.py   every setting, from environment variables (set in Terraform)
    loader.py     the active version: fetched, verified, self-tested, swapped in while running
    chunks.py     the watch's chunk format, and the chunk store the Backend writes (a folder or gs://)
    windows.py    an hour's windows from its chunks, cut and oriented as the data pipeline does
    store.py      what's kept of each patient-hour: its windows' wear and orientation, its feature sums
    scoring.py    scoring a patient's hours from their chunks and their kept past
    app.py        the HTTP API: /healthz, /readyz, /v1/model, /v1/score
    __main__.py   python -m serving: uvicorn on $PORT

    requirements.txt   the engine image's libraries (scoring only, no training ones)
"""
