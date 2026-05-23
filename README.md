# IPL AI Analytics Platform

An AI-driven IPL analytics ecosystem covering seasons 2008-2024 with interactive dashboards, live win probability, Dream11 team optimization, ball-by-ball commentary, semantic IPL search, player similarity, sentiment analysis, and auction strategy recommendations.

## What Is Included

- Streamlit dashboard with dark futuristic cricket UI.
- FastAPI backend for prediction, fantasy, commentary, chat, similarity, sentiment, and auction endpoints.
- Scikit-learn win-probability model with optional XGBoost activation when installed.
- TensorFlow readiness hook for neural model extensions when the optional dependency is available.
- Dream11 XI optimizer with captain, vice-captain, differentials, credit budget, role balance, and team limits.
- English and Hindi commentary generation.
- Cricket visualizations: wagon wheel, Manhattan graph, worm chart, venue heatmap, pitch map, and radar comparisons.
- Local semantic search chatbot using TF-IDF vectors, designed to be swapped for GPT plus a vector database.
- Docker Compose with Streamlit, FastAPI, and PostgreSQL services.

The repository runs out of the box using deterministic generated demo data for IPL-style seasons from 2008 to 2024. To use production match/player data, place CSV files in `data/` using the names documented in [data/README.md](data/README.md).

## Run Locally

```powershell
pip install -r requirements.txt
$env:PYTHONPATH="src"
streamlit run app.py
```

FastAPI:

```powershell
$env:PYTHONPATH="src"
uvicorn ipl_ai_platform.api:app --reload
```

Open:

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

## Docker

```powershell
docker compose up --build
```

## Tests

```powershell
pip install -e ".[dev]"
pytest
```

## API Examples

```powershell
Invoke-RestMethod http://localhost:8000/health
```

```powershell
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType "application/json" -Body '{
  "batting_team": "Chennai Super Kings",
  "bowling_team": "Mumbai Indians",
  "venue": "Wankhede Stadium",
  "target": 182,
  "current_score": 96,
  "wickets_lost": 3,
  "overs": 11.2,
  "season": 2024
}'
```
