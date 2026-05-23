from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


@dataclass(frozen=True)
class CommentaryInput:
    over: int
    ball: int
    batting_team: str
    bowling_team: str
    batter: str
    bowler: str
    runs: int
    wicket: bool
    score: int
    wickets: int
    target: int | None = None


def team_performance(matches: pd.DataFrame) -> pd.DataFrame:
    appearances = pd.concat(
        [
            matches[["season", "team1"]].rename(columns={"team1": "team"}),
            matches[["season", "team2"]].rename(columns={"team2": "team"}),
        ],
        ignore_index=True,
    )
    wins = matches.groupby(["season", "winner"]).size().rename("wins").reset_index()
    wins = wins.rename(columns={"winner": "team"})
    played = appearances.groupby(["season", "team"]).size().rename("matches").reset_index()
    frame = played.merge(wins, on=["season", "team"], how="left").fillna({"wins": 0})
    frame["losses"] = frame["matches"] - frame["wins"]
    frame["win_pct"] = (frame["wins"] / frame["matches"] * 100).round(2)
    return frame


def venue_analysis(matches: pd.DataFrame) -> pd.DataFrame:
    grouped = matches.groupby(["venue", "city"]).agg(
        matches=("match_id", "count"),
        avg_first_innings=("first_innings_runs", "mean"),
        avg_second_innings=("second_innings_runs", "mean"),
        chase_wins=("result_type", lambda values: int((values == "wickets").sum())),
        spin_bias=("venue_spin_bias", "mean"),
        batting_bias=("venue_batting_bias", "mean"),
    )
    grouped = grouped.reset_index()
    grouped["chase_win_pct"] = (grouped["chase_wins"] / grouped["matches"] * 100).round(2)
    grouped["avg_first_innings"] = grouped["avg_first_innings"].round(1)
    grouped["avg_second_innings"] = grouped["avg_second_innings"].round(1)
    return grouped.sort_values("matches", ascending=False)


def toss_impact(matches: pd.DataFrame) -> pd.DataFrame:
    frame = matches.copy()
    frame["toss_win_match_win"] = frame["toss_winner"] == frame["winner"]
    result = (
        frame.groupby(["season", "toss_decision"])
        .agg(matches=("match_id", "count"), wins_after_toss=("toss_win_match_win", "sum"))
        .reset_index()
    )
    result["toss_win_match_win_pct"] = (result["wins_after_toss"] / result["matches"] * 100).round(2)
    return result


def historical_trends(matches: pd.DataFrame) -> pd.DataFrame:
    trends = (
        matches.groupby("season")
        .agg(
            avg_first_innings=("first_innings_runs", "mean"),
            avg_second_innings=("second_innings_runs", "mean"),
            chase_win_pct=("result_type", lambda values: (values == "wickets").mean() * 100),
            avg_margin_runs=("margin_runs", "mean"),
            matches=("match_id", "count"),
        )
        .reset_index()
    )
    return trends.round(2)


def player_leaderboard(players: pd.DataFrame, season: int | None = None) -> pd.DataFrame:
    df = players.copy()
    if season:
        df = df[df["season"] == season]
    return (
        df.groupby(["player", "team", "role"])
        .agg(
            matches=("matches", "sum"),
            runs=("runs", "sum"),
            wickets=("wickets", "sum"),
            fantasy_points=("fantasy_points", "sum"),
            strike_rate=("strike_rate", "mean"),
            economy=("economy", "mean"),
            credits=("credits", "mean"),
            form_score=("form_score", "mean"),
            selection_pct=("selection_pct", "mean"),
        )
        .reset_index()
        .sort_values("fantasy_points", ascending=False)
        .round(2)
    )


def dream11_team(
    players: pd.DataFrame,
    season: int,
    team_a: str,
    team_b: str,
    venue: str,
    budget: float = 100.0,
) -> dict[str, pd.DataFrame | dict[str, str] | float]:
    pool = players[(players["season"] == season) & (players["team"].isin([team_a, team_b]))].copy()
    if pool.empty:
        pool = players[players["team"].isin([team_a, team_b])].copy()

    venue_multiplier = np.where(pool["role"].isin(["BOWL", "AR"]), 1.02, 1.0)
    pool["projected_points"] = (
        pool["fantasy_points"] / pool["matches"].clip(lower=1) * 1.72
        + pool["form_score"] * 0.85
        + pool["batting_rating"] * 0.18
        + pool["bowling_rating"] * 0.16
        + pool["opposition_index"] * 8
    ) * venue_multiplier
    pool["value_index"] = pool["projected_points"] / pool["credits"].clip(lower=1)

    role_limits = {"WK": (1, 4), "BAT": (3, 6), "AR": (1, 4), "BOWL": (3, 6)}
    selected = []

    for role, (minimum, _) in role_limits.items():
        role_pool = pool[pool["role"] == role].sort_values("value_index", ascending=False)
        selected.extend(role_pool.head(minimum).to_dict("records"))

    selected_names = {item["player"] for item in selected}
    remaining = pool[~pool["player"].isin(selected_names)].sort_values("value_index", ascending=False)
    for item in remaining.to_dict("records"):
        if len(selected) >= 11:
            break
        candidate = selected + [item]
        credits = sum(float(row["credits"]) for row in candidate)
        team_counts = pd.Series([row["team"] for row in candidate]).value_counts().to_dict()
        role_counts = pd.Series([row["role"] for row in candidate]).value_counts().to_dict()
        if credits > budget:
            continue
        if max(team_counts.values(), default=0) > 7:
            continue
        if any(role_counts.get(role, 0) > role_limits[role][1] for role in role_limits):
            continue
        selected.append(item)

    if len(selected) < 11:
        fallback = pool[~pool["player"].isin({item["player"] for item in selected})].sort_values(
            "projected_points", ascending=False
        )
        for item in fallback.to_dict("records"):
            if len(selected) >= 11:
                break
            if sum(float(row["credits"]) for row in selected + [item]) <= budget:
                selected.append(item)

    team = pd.DataFrame(selected).sort_values("projected_points", ascending=False).head(11)
    if team.empty:
        return {"team": team, "leadership": {}, "differentials": team, "total_credits": 0.0}

    leadership = {
        "captain": str(team.iloc[0]["player"]),
        "vice_captain": str(team.iloc[1]["player"] if len(team) > 1 else team.iloc[0]["player"]),
        "venue": venue,
    }
    differentials = team[team["selection_pct"] < 35].sort_values("projected_points", ascending=False).head(3)
    columns = [
        "player",
        "team",
        "role",
        "credits",
        "projected_points",
        "value_index",
        "selection_pct",
        "form_score",
    ]
    return {
        "team": team[columns].round(2),
        "leadership": leadership,
        "differentials": differentials[columns].round(2),
        "total_credits": round(float(team["credits"].sum()), 2),
    }


def generate_commentary(payload: CommentaryInput, language: str = "English") -> str:
    chase = ""
    if payload.target:
        needed = max(0, payload.target - payload.score)
        chase = f" {needed} needed from the remaining balls."
    if language.lower().startswith("hin"):
        if payload.wicket:
            return (
                f"{payload.over}.{payload.ball}: विकेट! {payload.bowler} ने {payload.batter} को आउट किया. "
                f"स्कोर {payload.score}/{payload.wickets}. अब दबाव {payload.bowling_team} के पक्ष में है."
            )
        if payload.runs == 6:
            shot = "छक्का"
        elif payload.runs == 4:
            shot = "चौका"
        elif payload.runs == 0:
            shot = "डॉट बॉल"
        else:
            shot = f"{payload.runs} रन"
        return (
            f"{payload.over}.{payload.ball}: {payload.batter} ने {payload.bowler} पर {shot} लिया. "
            f"{payload.batting_team} {payload.score}/{payload.wickets}. मैच का मोमेंटम बदल सकता है."
        )

    if payload.wicket:
        return (
            f"{payload.over}.{payload.ball}: Wicket. {payload.bowler} breaks through against {payload.batter}. "
            f"{payload.batting_team} are {payload.score}/{payload.wickets}.{chase}"
        )
    if payload.runs == 6:
        event = "launches it into the stands"
    elif payload.runs == 4:
        event = "threads the gap for four"
    elif payload.runs == 0:
        event = "is pinned down by a smart dot ball"
    else:
        event = f"works it around for {payload.runs}"
    return (
        f"{payload.over}.{payload.ball}: {payload.batter} {event} off {payload.bowler}. "
        f"{payload.batting_team} move to {payload.score}/{payload.wickets}.{chase}"
    )


class IPLChatbot:
    def __init__(self, matches: pd.DataFrame, players: pd.DataFrame) -> None:
        self.documents = self._build_documents(matches, players)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([doc["text"] for doc in self.documents])

    def _build_documents(self, matches: pd.DataFrame, players: pd.DataFrame) -> list[dict[str, str]]:
        docs: list[dict[str, str]] = []
        trends = historical_trends(matches)
        for row in trends.itertuples(index=False):
            docs.append(
                {
                    "title": f"Season {row.season} scoring trend",
                    "text": (
                        f"In IPL {row.season}, average first innings score was {row.avg_first_innings}, "
                        f"average second innings score was {row.avg_second_innings}, and chase win percentage "
                        f"was {row.chase_win_pct}."
                    ),
                }
            )
        leaders = player_leaderboard(players).head(30)
        for row in leaders.itertuples(index=False):
            docs.append(
                {
                    "title": f"{row.player} player profile",
                    "text": (
                        f"{row.player} plays for {row.team} as {row.role}. Aggregated fantasy points "
                        f"{row.fantasy_points}, runs {row.runs}, wickets {row.wickets}, strike rate "
                        f"{row.strike_rate}, economy {row.economy}."
                    ),
                }
            )
        venue = venue_analysis(matches)
        for row in venue.itertuples(index=False):
            docs.append(
                {
                    "title": f"{row.venue} venue profile",
                    "text": (
                        f"{row.venue} in {row.city} has hosted {row.matches} matches with average first innings "
                        f"score {row.avg_first_innings} and chase win percentage {row.chase_win_pct}."
                    ),
                }
            )
        return docs

    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix).flatten()
        order = scores.argsort()[::-1][:top_k]
        contexts = [self.documents[index] for index in order]
        if scores[order[0]] < 0.05:
            response = "I do not have a strong match in the local IPL knowledge base yet. Try asking about a player, venue, season scoring trend, toss impact, or fantasy picks."
        else:
            response = " ".join(context["text"] for context in contexts[:2])
        return {
            "answer": response,
            "sources": contexts,
            "confidence": round(float(scores[order[0]]), 3),
        }


def player_similarity(players: pd.DataFrame, player_name: str, season: int | None = None, n: int = 6) -> pd.DataFrame:
    df = player_leaderboard(players, season=season)
    features = ["runs", "wickets", "strike_rate", "economy", "fantasy_points", "form_score", "credits"]
    if player_name not in set(df["player"]):
        return pd.DataFrame(columns=["player", "team", "role", "similarity"])
    feature_frame = df[features].fillna(0)
    scaled = MinMaxScaler().fit_transform(feature_frame)
    index = int(df.index[df["player"] == player_name][0])
    scores = cosine_similarity([scaled[index]], scaled).flatten()
    result = df[["player", "team", "role"]].copy()
    result["similarity"] = scores
    result = result[result["player"] != player_name].sort_values("similarity", ascending=False).head(n)
    return result.round({"similarity": 3})


def sentiment_analysis(posts: list[str]) -> pd.DataFrame:
    positive = {
        "win",
        "great",
        "clutch",
        "brilliant",
        "fire",
        "dominant",
        "class",
        "unstoppable",
        "six",
        "wicket",
    }
    negative = {"loss", "poor", "choke", "injury", "expensive", "collapse", "slow", "weak", "dropped"}
    rows = []
    for post in posts:
        tokens = {token.strip(".,!?;:").lower() for token in post.split()}
        score = len(tokens & positive) - len(tokens & negative)
        sentiment = "positive" if score > 0 else "negative" if score < 0 else "neutral"
        rows.append({"post": post, "sentiment": sentiment, "score": score})
    return pd.DataFrame(rows)


def auction_strategy(players: pd.DataFrame, season: int, budget_remaining: float = 60.0) -> pd.DataFrame:
    board = player_leaderboard(players, season=season)
    role_scarcity = board.groupby("role")["fantasy_points"].transform(lambda values: 1 / values.rank(ascending=False))
    board["auction_value"] = (
        board["fantasy_points"] / board["credits"].clip(lower=1)
        + board["form_score"] * 0.45
        + role_scarcity * 18
        - board["selection_pct"] * 0.04
    )
    affordable = board[board["credits"] <= max(6.0, budget_remaining / 4)].copy()
    if affordable.empty:
        affordable = board.copy()
    return affordable.sort_values("auction_value", ascending=False).head(12).round(2)
