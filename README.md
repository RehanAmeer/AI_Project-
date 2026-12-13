# CricIntel AI

CricIntel AI is a Streamlit application and FastAPI-backed web application for verified men's Full Member T20 Internationals.

## FastAPI application

From the project root in Windows PowerShell, install dependencies and start the backend:

```powershell
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Sample mode is enabled by default and uses the saved API.SH samples without making external requests. For real API.SH requests, create `.env` from `.env.example`, set `USE_SAMPLE_DATA=false`, and configure `CRICKET_API_KEY`. Provider requests are subject to the SQLite-backed quota and cache.

## Local analytics dataset

The analytics and replay endpoints need `data/analytics.sqlite`. Put Cricsheet JSON files for eligible men's T20 Internationals in `data/raw`, then run:

```powershell
python -m backend.build_data
```

The replay endpoints also require the saved model artifact. It is included at `models/win_prob.pkl`; to regenerate the model and metrics from the local dataset, run:

```powershell
python -m backend.train_winprob
```

`data/*.sqlite` and `.env` are intentionally ignored by Git. Do not commit provider credentials or local database files.

## Tests

```powershell
python -m pytest -q
```
