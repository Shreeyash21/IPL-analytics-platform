from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MATCH_CSV = DATA_DIR / "ipl_matches_2008_2024.csv"
PLAYER_CSV = DATA_DIR / "ipl_player_stats_2008_2024.csv"


SEASONS = list(range(2008, 2025))

TEAMS = [
    "Chennai Super Kings",
    "Mumbai Indians",
    "Royal Challengers Bengaluru",
    "Kolkata Knight Riders",
    "Rajasthan Royals",
    "Delhi Capitals",
    "Punjab Kings",
    "Sunrisers Hyderabad",
    "Gujarat Titans",
    "Lucknow Super Giants",
]

TEAM_ABBR = {
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Rajasthan Royals": "RR",
    "Delhi Capitals": "DC",
    "Punjab Kings": "PBKS",
    "Sunrisers Hyderabad": "SRH",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
}

TEAM_COLOURS = {
    "Chennai Super Kings": "#f8cd46",
    "Mumbai Indians": "#4aa3ff",
    "Royal Challengers Bengaluru": "#d93939",
    "Kolkata Knight Riders": "#9f7aea",
    "Rajasthan Royals": "#f472b6",
    "Delhi Capitals": "#60a5fa",
    "Punjab Kings": "#ef4444",
    "Sunrisers Hyderabad": "#f97316",
    "Gujarat Titans": "#22d3ee",
    "Lucknow Super Giants": "#38bdf8",
}

VENUES = [
    {
        "venue": "M. A. Chidambaram Stadium",
        "city": "Chennai",
        "batting_bias": -0.05,
        "spin_bias": 0.23,
        "chase_bias": -0.04,
    },
    {
        "venue": "Wankhede Stadium",
        "city": "Mumbai",
        "batting_bias": 0.18,
        "spin_bias": -0.08,
        "chase_bias": 0.12,
    },
    {
        "venue": "M. Chinnaswamy Stadium",
        "city": "Bengaluru",
        "batting_bias": 0.24,
        "spin_bias": -0.12,
        "chase_bias": 0.09,
    },
    {
        "venue": "Eden Gardens",
        "city": "Kolkata",
        "batting_bias": 0.07,
        "spin_bias": 0.12,
        "chase_bias": 0.03,
    },
    {
        "venue": "Sawai Mansingh Stadium",
        "city": "Jaipur",
        "batting_bias": -0.02,
        "spin_bias": 0.08,
        "chase_bias": -0.01,
    },
    {
        "venue": "Arun Jaitley Stadium",
        "city": "Delhi",
        "batting_bias": 0.15,
        "spin_bias": 0.03,
        "chase_bias": 0.04,
    },
    {
        "venue": "Rajiv Gandhi International Stadium",
        "city": "Hyderabad",
        "batting_bias": 0.04,
        "spin_bias": 0.02,
        "chase_bias": 0.06,
    },
    {
        "venue": "Narendra Modi Stadium",
        "city": "Ahmedabad",
        "batting_bias": 0.09,
        "spin_bias": 0.05,
        "chase_bias": 0.02,
    },
    {
        "venue": "Ekana Cricket Stadium",
        "city": "Lucknow",
        "batting_bias": -0.08,
        "spin_bias": 0.17,
        "chase_bias": -0.06,
    },
    {
        "venue": "PCA Stadium",
        "city": "Mohali",
        "batting_bias": 0.12,
        "spin_bias": -0.04,
        "chase_bias": 0.05,
    },
]


BASE_TEAM_STRENGTH = {
    "Chennai Super Kings": 0.72,
    "Mumbai Indians": 0.71,
    "Kolkata Knight Riders": 0.62,
    "Rajasthan Royals": 0.56,
    "Royal Challengers Bengaluru": 0.58,
    "Sunrisers Hyderabad": 0.55,
    "Delhi Capitals": 0.52,
    "Punjab Kings": 0.49,
    "Gujarat Titans": 0.61,
    "Lucknow Super Giants": 0.57,
}


PLAYER_POOL = [
    ("MS Dhoni", "Chennai Super Kings", "WK", 9.0, 78, 19, 44),
    ("Ruturaj Gaikwad", "Chennai Super Kings", "BAT", 8.5, 86, 11, 40),
    ("Ravindra Jadeja", "Chennai Super Kings", "AR", 9.0, 72, 66, 31),
    ("Deepak Chahar", "Chennai Super Kings", "BOWL", 7.5, 34, 74, 29),
    ("Shivam Dube", "Chennai Super Kings", "BAT", 8.0, 82, 18, 18),
    ("Ajinkya Rahane", "Chennai Super Kings", "BAT", 7.5, 74, 4, 42),
    ("Matheesha Pathirana", "Chennai Super Kings", "BOWL", 8.0, 18, 84, 10),
    ("Daryl Mitchell", "Chennai Super Kings", "AR", 8.0, 77, 45, 24),
    ("Tushar Deshpande", "Chennai Super Kings", "BOWL", 7.0, 16, 72, 14),
    ("Moeen Ali", "Chennai Super Kings", "AR", 8.0, 73, 63, 31),
    ("Devon Conway", "Chennai Super Kings", "WK", 8.5, 85, 3, 22),
    ("Rohit Sharma", "Mumbai Indians", "BAT", 9.0, 82, 7, 55),
    ("Suryakumar Yadav", "Mumbai Indians", "BAT", 9.5, 91, 4, 49),
    ("Jasprit Bumrah", "Mumbai Indians", "BOWL", 9.0, 18, 94, 38),
    ("Hardik Pandya", "Mumbai Indians", "AR", 8.5, 76, 58, 35),
    ("Ishan Kishan", "Mumbai Indians", "WK", 8.5, 83, 3, 28),
    ("Tilak Varma", "Mumbai Indians", "BAT", 8.0, 80, 18, 16),
    ("Tim David", "Mumbai Indians", "BAT", 7.5, 78, 12, 18),
    ("Piyush Chawla", "Mumbai Indians", "BOWL", 7.5, 18, 78, 45),
    ("Gerald Coetzee", "Mumbai Indians", "BOWL", 7.5, 24, 79, 11),
    ("Dewald Brevis", "Mumbai Indians", "BAT", 7.0, 75, 8, 8),
    ("Nehal Wadhera", "Mumbai Indians", "BAT", 7.0, 72, 9, 9),
    ("Virat Kohli", "Royal Challengers Bengaluru", "BAT", 10.0, 92, 6, 72),
    ("Faf du Plessis", "Royal Challengers Bengaluru", "BAT", 8.5, 84, 3, 45),
    ("Glenn Maxwell", "Royal Challengers Bengaluru", "AR", 8.5, 79, 54, 34),
    ("Mohammed Siraj", "Royal Challengers Bengaluru", "BOWL", 8.0, 28, 76, 31),
    ("Dinesh Karthik", "Royal Challengers Bengaluru", "WK", 7.5, 76, 3, 43),
    ("Rajat Patidar", "Royal Challengers Bengaluru", "BAT", 8.0, 82, 4, 18),
    ("Cameron Green", "Royal Challengers Bengaluru", "AR", 8.5, 78, 64, 17),
    ("Karn Sharma", "Royal Challengers Bengaluru", "BOWL", 7.0, 18, 72, 30),
    ("Reece Topley", "Royal Challengers Bengaluru", "BOWL", 7.5, 16, 78, 20),
    ("Mahipal Lomror", "Royal Challengers Bengaluru", "AR", 7.0, 70, 42, 16),
    ("Anuj Rawat", "Royal Challengers Bengaluru", "WK", 7.0, 68, 3, 9),
    ("Andre Russell", "Kolkata Knight Riders", "AR", 9.0, 87, 72, 34),
    ("Sunil Narine", "Kolkata Knight Riders", "AR", 8.5, 74, 88, 28),
    ("Shreyas Iyer", "Kolkata Knight Riders", "BAT", 8.5, 80, 4, 43),
    ("Mitchell Starc", "Kolkata Knight Riders", "BOWL", 8.5, 20, 86, 24),
    ("Rinku Singh", "Kolkata Knight Riders", "BAT", 8.0, 84, 5, 15),
    ("Venkatesh Iyer", "Kolkata Knight Riders", "AR", 8.0, 78, 40, 18),
    ("Phil Salt", "Kolkata Knight Riders", "WK", 8.5, 86, 3, 18),
    ("Varun Chakravarthy", "Kolkata Knight Riders", "BOWL", 8.0, 17, 85, 23),
    ("Harshit Rana", "Kolkata Knight Riders", "BOWL", 7.5, 18, 78, 11),
    ("Nitish Rana", "Kolkata Knight Riders", "BAT", 7.5, 76, 16, 29),
    ("Ramandeep Singh", "Kolkata Knight Riders", "AR", 7.0, 70, 39, 9),
    ("Sanju Samson", "Rajasthan Royals", "WK", 9.0, 86, 3, 48),
    ("Jos Buttler", "Rajasthan Royals", "WK", 9.5, 93, 2, 46),
    ("Yuzvendra Chahal", "Rajasthan Royals", "BOWL", 8.5, 18, 89, 33),
    ("Riyan Parag", "Rajasthan Royals", "AR", 7.5, 75, 46, 21),
    ("Yashasvi Jaiswal", "Rajasthan Royals", "BAT", 9.0, 90, 4, 17),
    ("Shimron Hetmyer", "Rajasthan Royals", "BAT", 8.0, 80, 3, 24),
    ("Trent Boult", "Rajasthan Royals", "BOWL", 8.5, 20, 86, 34),
    ("Ravichandran Ashwin", "Rajasthan Royals", "AR", 8.0, 58, 80, 42),
    ("Avesh Khan", "Rajasthan Royals", "BOWL", 7.5, 20, 78, 18),
    ("Dhruv Jurel", "Rajasthan Royals", "WK", 7.5, 73, 3, 10),
    ("Sandeep Sharma", "Rajasthan Royals", "BOWL", 7.5, 18, 77, 34),
    ("Rishabh Pant", "Delhi Capitals", "WK", 9.0, 87, 4, 44),
    ("David Warner", "Delhi Capitals", "BAT", 8.5, 83, 3, 55),
    ("Axar Patel", "Delhi Capitals", "AR", 8.0, 70, 68, 27),
    ("Kuldeep Yadav", "Delhi Capitals", "BOWL", 8.0, 17, 86, 28),
    ("Prithvi Shaw", "Delhi Capitals", "BAT", 7.5, 78, 3, 21),
    ("Jake Fraser-McGurk", "Delhi Capitals", "BAT", 8.0, 88, 4, 7),
    ("Tristan Stubbs", "Delhi Capitals", "WK", 8.0, 82, 9, 12),
    ("Anrich Nortje", "Delhi Capitals", "BOWL", 8.0, 18, 82, 25),
    ("Mukesh Kumar", "Delhi Capitals", "BOWL", 7.5, 16, 76, 14),
    ("Lalit Yadav", "Delhi Capitals", "AR", 7.0, 67, 44, 14),
    ("Khaleel Ahmed", "Delhi Capitals", "BOWL", 7.5, 17, 77, 18),
    ("Shikhar Dhawan", "Punjab Kings", "BAT", 8.5, 80, 4, 61),
    ("Liam Livingstone", "Punjab Kings", "AR", 8.0, 82, 50, 23),
    ("Arshdeep Singh", "Punjab Kings", "BOWL", 8.0, 25, 79, 29),
    ("Sam Curran", "Punjab Kings", "AR", 8.5, 72, 70, 26),
    ("Jonny Bairstow", "Punjab Kings", "WK", 8.0, 81, 3, 31),
    ("Jitesh Sharma", "Punjab Kings", "WK", 7.5, 76, 3, 15),
    ("Kagiso Rabada", "Punjab Kings", "BOWL", 8.5, 22, 86, 29),
    ("Harpreet Brar", "Punjab Kings", "AR", 7.0, 62, 63, 13),
    ("Rahul Chahar", "Punjab Kings", "BOWL", 7.5, 17, 78, 19),
    ("Prabhsimran Singh", "Punjab Kings", "BAT", 7.5, 76, 3, 12),
    ("Shashank Singh", "Punjab Kings", "AR", 7.5, 75, 38, 10),
    ("Pat Cummins", "Sunrisers Hyderabad", "BOWL", 8.5, 36, 82, 24),
    ("Abhishek Sharma", "Sunrisers Hyderabad", "AR", 8.0, 83, 42, 24),
    ("Heinrich Klaasen", "Sunrisers Hyderabad", "WK", 9.0, 90, 2, 31),
    ("Bhuvneshwar Kumar", "Sunrisers Hyderabad", "BOWL", 8.0, 20, 78, 41),
    ("Travis Head", "Sunrisers Hyderabad", "BAT", 9.0, 91, 6, 25),
    ("Aiden Markram", "Sunrisers Hyderabad", "BAT", 8.0, 78, 24, 25),
    ("Abdul Samad", "Sunrisers Hyderabad", "BAT", 7.5, 74, 6, 12),
    ("T Natarajan", "Sunrisers Hyderabad", "BOWL", 8.0, 17, 82, 22),
    ("Mayank Markande", "Sunrisers Hyderabad", "BOWL", 7.5, 17, 79, 15),
    ("Shahbaz Ahmed", "Sunrisers Hyderabad", "AR", 7.5, 68, 61, 15),
    ("Washington Sundar", "Sunrisers Hyderabad", "AR", 7.5, 66, 64, 19),
    ("Shubman Gill", "Gujarat Titans", "BAT", 9.5, 89, 3, 44),
    ("Rashid Khan", "Gujarat Titans", "BOWL", 9.0, 45, 93, 26),
    ("David Miller", "Gujarat Titans", "BAT", 8.0, 80, 2, 29),
    ("Mohit Sharma", "Gujarat Titans", "BOWL", 7.5, 19, 77, 23),
    ("Wriddhiman Saha", "Gujarat Titans", "WK", 7.5, 72, 3, 39),
    ("Sai Sudharsan", "Gujarat Titans", "BAT", 8.0, 84, 5, 11),
    ("Rahul Tewatia", "Gujarat Titans", "AR", 7.5, 74, 48, 18),
    ("Noor Ahmad", "Gujarat Titans", "BOWL", 7.5, 18, 82, 9),
    ("Umesh Yadav", "Gujarat Titans", "BOWL", 7.5, 17, 76, 41),
    ("Kane Williamson", "Gujarat Titans", "BAT", 8.0, 78, 3, 38),
    ("Vijay Shankar", "Gujarat Titans", "AR", 7.0, 69, 44, 21),
    ("KL Rahul", "Lucknow Super Giants", "WK", 9.0, 84, 3, 50),
    ("Nicholas Pooran", "Lucknow Super Giants", "WK", 8.5, 90, 2, 28),
    ("Marcus Stoinis", "Lucknow Super Giants", "AR", 8.5, 77, 56, 24),
    ("Ravi Bishnoi", "Lucknow Super Giants", "BOWL", 8.0, 16, 84, 22),
    ("Quinton de Kock", "Lucknow Super Giants", "WK", 8.5, 83, 3, 39),
    ("Devdutt Padikkal", "Lucknow Super Giants", "BAT", 7.5, 77, 3, 15),
    ("Ayush Badoni", "Lucknow Super Giants", "BAT", 7.0, 72, 12, 10),
    ("Krunal Pandya", "Lucknow Super Giants", "AR", 7.5, 67, 66, 27),
    ("Naveen-ul-Haq", "Lucknow Super Giants", "BOWL", 7.5, 17, 79, 12),
    ("Mayank Yadav", "Lucknow Super Giants", "BOWL", 8.0, 16, 86, 6),
    ("Deepak Hooda", "Lucknow Super Giants", "AR", 7.0, 68, 38, 20),
]


@dataclass(frozen=True)
class DataSourceInfo:
    matches_source: str
    players_source: str
    is_demo_data: bool


def venue_frame() -> pd.DataFrame:
    return pd.DataFrame(VENUES)


def base_players() -> pd.DataFrame:
    rows = []
    for player, team, role, credits, batting, bowling, experience in PLAYER_POOL:
        rows.append(
            {
                "player": player,
                "team": team,
                "role": role,
                "credits": credits,
                "batting_rating": batting,
                "bowling_rating": bowling,
                "experience": experience,
            }
        )
    return pd.DataFrame(rows)


def _venue_lookup() -> dict[str, dict[str, float | str]]:
    return {item["venue"]: item for item in VENUES}


def _season_team_strength(season: int, team: str) -> float:
    base = BASE_TEAM_STRENGTH[team]
    era_wave = 0.06 * np.sin((season - 2008) / 2.8 + len(team) / 5.0)
    expansion_penalty = 0
    if team == "Gujarat Titans" and season < 2022:
        expansion_penalty = -0.08
    if team == "Lucknow Super Giants" and season < 2022:
        expansion_penalty = -0.07
    if team == "Chennai Super Kings" and season in {2016, 2017}:
        expansion_penalty = -0.22
    return float(np.clip(base + era_wave + expansion_penalty, 0.25, 0.88))


def _active_teams(season: int) -> list[str]:
    teams = [team for team in TEAMS if team not in {"Gujarat Titans", "Lucknow Super Giants"}]
    if season >= 2022:
        teams = TEAMS.copy()
    if season in {2016, 2017}:
        teams = [team for team in teams if team != "Chennai Super Kings"]
    return teams


def _sample_player_of_match(rng: np.random.Generator, winner: str) -> str:
    team_players = [row[0] for row in PLAYER_POOL if row[1] == winner]
    if not team_players:
        team_players = [row[0] for row in PLAYER_POOL]
    return str(rng.choice(team_players))


def generate_match_data(seed: int = 1818) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    venues = venue_frame()
    rows = []
    match_id = 1

    for season in SEASONS:
        teams = _active_teams(season)
        matches_in_season = 74 if season >= 2022 else 60 if season < 2011 else 70
        for game in range(matches_in_season):
            team1, team2 = rng.choice(teams, size=2, replace=False)
            venue = venues.iloc[int(rng.integers(0, len(venues)))].to_dict()
            toss_winner = str(rng.choice([team1, team2]))
            toss_decision = str(rng.choice(["bat", "field"], p=[0.38, 0.62]))
            bat_first = toss_winner if toss_decision == "bat" else (team2 if toss_winner == team1 else team1)
            chase_team = team2 if bat_first == team1 else team1

            first_strength = _season_team_strength(season, bat_first)
            chase_strength = _season_team_strength(season, chase_team)
            venue_run_delta = int(venue["batting_bias"] * 40)
            base_score = rng.normal(163 + venue_run_delta + (season - 2008) * 0.7, 18)
            first_runs = int(np.clip(base_score + first_strength * 20, 92, 248))
            first_wickets = int(np.clip(rng.normal(6.6 - first_strength * 1.5, 1.9), 0, 10))

            chase_edge = (chase_strength - first_strength) * 38 + venue["chase_bias"] * 42
            second_runs = int(np.clip(first_runs + rng.normal(chase_edge - 4, 17), 78, 252))
            second_wickets = int(np.clip(rng.normal(6.8 - chase_strength * 1.2, 2.1), 0, 10))

            if second_runs > first_runs:
                winner = chase_team
                result_type = "wickets"
                margin_wickets = max(1, 10 - second_wickets)
                margin_runs = 0
            else:
                winner = bat_first
                result_type = "runs"
                margin_runs = max(1, first_runs - second_runs)
                margin_wickets = 0

            rows.append(
                {
                    "match_id": match_id,
                    "season": season,
                    "date": pd.Timestamp(season, 3, 20) + pd.Timedelta(days=int(game * 2)),
                    "venue": venue["venue"],
                    "city": venue["city"],
                    "team1": team1,
                    "team2": team2,
                    "toss_winner": toss_winner,
                    "toss_decision": toss_decision,
                    "bat_first": bat_first,
                    "chase_team": chase_team,
                    "first_innings_runs": first_runs,
                    "first_innings_wickets": first_wickets,
                    "second_innings_runs": second_runs,
                    "second_innings_wickets": second_wickets,
                    "winner": winner,
                    "result_type": result_type,
                    "margin_runs": margin_runs,
                    "margin_wickets": margin_wickets,
                    "player_of_match": _sample_player_of_match(rng, winner),
                    "venue_batting_bias": venue["batting_bias"],
                    "venue_spin_bias": venue["spin_bias"],
                    "venue_chase_bias": venue["chase_bias"],
                }
            )
            match_id += 1

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def generate_player_data(matches: pd.DataFrame, seed: int = 2424) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = base_players()
    rows = []
    team_season_matches = (
        matches.melt(id_vars=["season"], value_vars=["team1", "team2"], value_name="team")
        .groupby(["season", "team"])
        .size()
        .rename("team_matches")
        .reset_index()
    )
    team_match_lookup = {
        (int(row.season), row.team): int(row.team_matches)
        for row in team_season_matches.itertuples(index=False)
    }

    for season in SEASONS:
        for player in base.itertuples(index=False):
            team_matches = team_match_lookup.get((season, player.team), int(rng.integers(8, 15)))
            availability = rng.uniform(0.68, 1.0)
            played = int(np.clip(round(team_matches * availability), 4, team_matches))
            age_curve = 1 + 0.08 * np.sin((season - 2008) / 3 + player.experience / 12)
            batting_form = player.batting_rating * age_curve + rng.normal(0, 5)
            bowling_form = player.bowling_rating * age_curve + rng.normal(0, 5)

            balls = int(max(played * rng.normal(19, 5), played * 6))
            batting_rate = np.clip(104 + batting_form * 0.72 + rng.normal(0, 7), 85, 190)
            runs = int(max(0, balls * batting_rate / 100 * rng.uniform(0.55, 1.15)))

            bowling_overs = max(0, played * rng.normal(2.0 if player.role in {"AR", "BOWL"} else 0.35, 0.7))
            wickets = int(max(0, bowling_overs * (bowling_form / 100) * rng.uniform(0.18, 0.42)))
            economy = float(np.clip(10.2 - bowling_form * 0.035 + rng.normal(0, 0.6), 5.6, 11.8))
            batting_avg = runs / max(1, int(played * rng.uniform(0.55, 0.95)))
            fantasy_points = (
                runs
                + wickets * 25
                + played * 4
                + (batting_rate - 120) * 0.8
                + (9.5 - economy) * 9
                + player.experience * 0.25
            )
            selection_pct = float(np.clip(18 + fantasy_points / 42 + rng.normal(0, 9), 2, 88))

            rows.append(
                {
                    "season": season,
                    "player": player.player,
                    "team": player.team,
                    "role": player.role,
                    "matches": played,
                    "runs": runs,
                    "balls": balls,
                    "strike_rate": round(float(batting_rate), 2),
                    "batting_average": round(float(batting_avg), 2),
                    "wickets": wickets,
                    "economy": round(economy, 2),
                    "credits": float(player.credits),
                    "batting_rating": round(float(batting_form), 2),
                    "bowling_rating": round(float(bowling_form), 2),
                    "form_score": round(float(np.clip(fantasy_points / max(1, played) / 7.5, 0, 100)), 2),
                    "fantasy_points": round(float(max(0, fantasy_points)), 2),
                    "selection_pct": round(selection_pct, 2),
                    "venue_impact": round(float(rng.normal(0, 0.09)), 3),
                    "opposition_index": round(float(rng.uniform(0.86, 1.16)), 3),
                }
            )

    return pd.DataFrame(rows)


def _load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


@lru_cache(maxsize=1)
def load_matches() -> pd.DataFrame:
    csv = _load_csv(MATCH_CSV)
    if csv is not None:
        return csv
    return generate_match_data()


@lru_cache(maxsize=1)
def load_players() -> pd.DataFrame:
    csv = _load_csv(PLAYER_CSV)
    if csv is not None:
        return csv
    return generate_player_data(load_matches())


def data_source_info() -> DataSourceInfo:
    matches_real = MATCH_CSV.exists()
    players_real = PLAYER_CSV.exists()
    return DataSourceInfo(
        matches_source=str(MATCH_CSV if matches_real else "deterministic generated demo data"),
        players_source=str(PLAYER_CSV if players_real else "deterministic generated demo data"),
        is_demo_data=not (matches_real and players_real),
    )


def filtered_matches(
    matches: pd.DataFrame,
    seasons: tuple[int, int] | None = None,
    team: str | None = None,
    venue: str | None = None,
) -> pd.DataFrame:
    df = matches.copy()
    if seasons:
        start, end = seasons
        df = df[(df["season"] >= start) & (df["season"] <= end)]
    if team and team != "All Teams":
        df = df[(df["team1"] == team) | (df["team2"] == team)]
    if venue and venue != "All Venues":
        df = df[df["venue"] == venue]
    return df
