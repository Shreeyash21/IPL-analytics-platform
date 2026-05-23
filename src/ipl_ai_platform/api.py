from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .analytics import (
    CommentaryInput,
    IPLChatbot,
    auction_strategy,
    dream11_team,
    generate_commentary,
    player_similarity,
    sentiment_analysis,
)
from .data import TEAMS, VENUES, data_source_info, load_matches, load_players
from .models import MatchState, predict_win_probability, train_match_predictor


app = FastAPI(
    title="IPL AI Analytics Platform API",
    description="Prediction, fantasy, commentary, semantic search, and analytics endpoints for IPL 2008-2024.",
    version="0.1.0",
)


class PredictRequest(BaseModel):
    batting_team: str = Field(default=TEAMS[0])
    bowling_team: str = Field(default=TEAMS[1])
    venue: str = Field(default=VENUES[0]["venue"])
    target: int = Field(default=182, ge=1, le=300)
    current_score: int = Field(default=94, ge=0, le=300)
    wickets_lost: int = Field(default=3, ge=0, le=10)
    overs: float = Field(default=11.2, ge=0.1, le=20)
    season: int = Field(default=2024, ge=2008, le=2024)


class FantasyRequest(BaseModel):
    season: int = Field(default=2024, ge=2008, le=2024)
    team_a: str = Field(default=TEAMS[0])
    team_b: str = Field(default=TEAMS[1])
    venue: str = Field(default=VENUES[0]["venue"])
    budget: float = Field(default=100, ge=50, le=120)


class CommentaryRequest(BaseModel):
    over: int = 16
    ball: int = 4
    batting_team: str = TEAMS[0]
    bowling_team: str = TEAMS[1]
    batter: str = "Virat Kohli"
    bowler: str = "Jasprit Bumrah"
    runs: int = Field(default=4, ge=0, le=6)
    wicket: bool = False
    score: int = 148
    wickets: int = 4
    target: int | None = 182
    language: str = "English"


class ChatRequest(BaseModel):
    question: str


class SentimentRequest(BaseModel):
    posts: list[str]


def _dump(model: BaseModel) -> dict:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()


@app.get("/health")
def health() -> dict[str, object]:
    source = data_source_info()
    bundle = train_match_predictor()
    return {
        "status": "ok",
        "matches": int(len(load_matches())),
        "players": int(len(load_players())),
        "model": bundle.algorithm,
        "metrics": bundle.metrics,
        "data_source": source.__dict__,
    }


@app.post("/predict")
def predict(payload: PredictRequest) -> dict[str, object]:
    state = MatchState(**_dump(payload))
    return predict_win_probability(state)


@app.post("/fantasy")
def fantasy(payload: FantasyRequest) -> dict[str, object]:
    result = dream11_team(load_players(), **_dump(payload))
    return {
        "team": result["team"].to_dict(orient="records"),
        "leadership": result["leadership"],
        "differentials": result["differentials"].to_dict(orient="records"),
        "total_credits": result["total_credits"],
    }


@app.post("/commentary")
def commentary(payload: CommentaryRequest) -> dict[str, str]:
    data = _dump(payload)
    language = data.pop("language")
    return {"commentary": generate_commentary(CommentaryInput(**data), language=language)}


@app.post("/chat")
def chat(payload: ChatRequest) -> dict[str, object]:
    bot = IPLChatbot(load_matches(), load_players())
    return bot.answer(payload.question)


@app.get("/similarity/{player_name}")
def similarity(player_name: str, season: int = 2024) -> list[dict[str, object]]:
    return player_similarity(load_players(), player_name, season=season).to_dict(orient="records")


@app.post("/sentiment")
def sentiment(payload: SentimentRequest) -> list[dict[str, object]]:
    return sentiment_analysis(payload.posts).to_dict(orient="records")


@app.get("/auction")
def auction(season: int = 2024, budget_remaining: float = 60.0) -> list[dict[str, object]]:
    return auction_strategy(load_players(), season, budget_remaining).to_dict(orient="records")
