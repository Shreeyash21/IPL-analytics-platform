from ipl_ai_platform.analytics import (
    CommentaryInput,
    IPLChatbot,
    dream11_team,
    generate_commentary,
    player_similarity,
    sentiment_analysis,
)
from ipl_ai_platform.data import load_matches, load_players
from ipl_ai_platform.models import MatchState, predict_win_probability, train_match_predictor


def test_data_spans_2008_to_2024():
    matches = load_matches()
    assert matches["season"].min() == 2008
    assert matches["season"].max() == 2024
    assert {"team1", "team2", "winner", "venue"}.issubset(matches.columns)


def test_prediction_probability_range():
    bundle = train_match_predictor()
    state = MatchState(
        batting_team="Chennai Super Kings",
        bowling_team="Mumbai Indians",
        venue="Wankhede Stadium",
        target=182,
        current_score=96,
        wickets_lost=3,
        overs=11.2,
        season=2024,
    )
    result = predict_win_probability(state, bundle)
    assert 0 <= result["batting_win_probability"] <= 1
    assert 0 <= result["bowling_win_probability"] <= 1


def test_dream11_team_shape_and_budget():
    players = load_players()
    result = dream11_team(players, 2024, "Chennai Super Kings", "Mumbai Indians", "Wankhede Stadium", 100)
    team = result["team"]
    assert len(team) == 11
    assert result["total_credits"] <= 100
    assert {"captain", "vice_captain"}.issubset(result["leadership"])


def test_commentary_and_semantic_search():
    payload = CommentaryInput(
        over=18,
        ball=2,
        batting_team="Royal Challengers Bengaluru",
        bowling_team="Mumbai Indians",
        batter="Virat Kohli",
        bowler="Jasprit Bumrah",
        runs=4,
        wicket=False,
        score=166,
        wickets=4,
        target=190,
    )
    english = generate_commentary(payload, "English")
    hindi = generate_commentary(payload, "Hindi")
    assert "Virat Kohli" in english
    assert "Virat Kohli" in hindi

    bot = IPLChatbot(load_matches(), load_players())
    answer = bot.answer("Which venue helps chasing teams?")
    assert answer["confidence"] >= 0
    assert answer["sources"]


def test_similarity_and_sentiment():
    similar = player_similarity(load_players(), "Virat Kohli", season=2024)
    assert not similar.empty

    sentiment = sentiment_analysis(["Brilliant win", "Poor bowling collapse"])
    assert set(sentiment["sentiment"]).issubset({"positive", "negative", "neutral"})
