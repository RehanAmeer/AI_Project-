# FastAPI Match Center

From the project root in Windows PowerShell, start the backend with:

```powershell
uvicorn backend.main:app --reload
```

Sample mode is enabled by default with `USE_SAMPLE_DATA=true`; it reads the saved API.SH payloads and makes no external requests.

For real API.SH data, create `.env` from `.env.example`, set `USE_SAMPLE_DATA=false`, and provide `CRICKET_API_KEY`. Then run the same Uvicorn command. Real requests are limited by the persistent monthly and daily budget.

The AI Analyst requires `GROQ_API_KEY`. LangSmith tracing is optional and disabled by default; to enable it, set `LANGSMITH_TRACING=true` and provide `LANGSMITH_API_KEY`. `LANGSMITH_PROJECT` optionally selects the tracing project and defaults to `CricIntelAI`.
