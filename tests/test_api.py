from fastapi.testclient import TestClient

from ipl_ai_platform.api import app


client = TestClient(app)


def test_api_health_and_prediction():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    prediction = client.post(
        "/predict",
        json={
            "batting_team": "Chennai Super Kings",
            "bowling_team": "Mumbai Indians",
            "venue": "Wankhede Stadium",
            "target": 182,
            "current_score": 96,
            "wickets_lost": 3,
            "overs": 11.2,
            "season": 2024,
        },
    )
    assert prediction.status_code == 200
    assert 0 <= prediction.json()["batting_win_probability"] <= 1


def test_api_fantasy_and_commentary():
    fantasy = client.post(
        "/fantasy",
        json={
            "season": 2024,
            "team_a": "Chennai Super Kings",
            "team_b": "Mumbai Indians",
            "venue": "Wankhede Stadium",
            "budget": 100,
        },
    )
    assert fantasy.status_code == 200
    assert len(fantasy.json()["team"]) == 11

    commentary = client.post(
        "/commentary",
        json={
            "over": 18,
            "ball": 2,
            "batting_team": "Royal Challengers Bengaluru",
            "bowling_team": "Mumbai Indians",
            "batter": "Virat Kohli",
            "bowler": "Jasprit Bumrah",
            "runs": 4,
            "wicket": False,
            "score": 166,
            "wickets": 4,
            "target": 190,
            "language": "Hindi",
        },
    )
    assert commentary.status_code == 200
    assert "Virat Kohli" in commentary.json()["commentary"]
