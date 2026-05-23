from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import TEAMS, VENUES, load_matches


@dataclass(frozen=True)
class MatchState:
    batting_team: str
    bowling_team: str
    venue: str
    target: int
    current_score: int
    wickets_lost: int
    overs: float
    season: int = 2024

    @property
    def balls_remaining(self) -> int:
        return max(0, int(round(120 - self.overs * 6)))

    @property
    def required_runs(self) -> int:
        return max(0, int(self.target - self.current_score))

    @property
    def current_run_rate(self) -> float:
        return 0.0 if self.overs <= 0 else self.current_score / self.overs

    @property
    def required_run_rate(self) -> float:
        remaining_overs = self.balls_remaining / 6
        if self.required_runs <= 0:
            return 0.0
        if remaining_overs <= 0:
            return 36.0
        return self.required_runs / remaining_overs

    @property
    def resources_remaining(self) -> float:
        wicket_resource = max(0, 10 - self.wickets_lost) / 10
        over_resource = self.balls_remaining / 120
        return round((wicket_resource * 0.58 + over_resource * 0.42) * 100, 2)


@dataclass
class ModelBundle:
    model: Pipeline
    metrics: dict[str, float | str]
    algorithm: str


def _venue_features(venue: str) -> dict[str, float]:
    lookup = {item["venue"]: item for item in VENUES}
    item = lookup.get(venue, VENUES[0])
    return {
        "venue_batting_bias": float(item["batting_bias"]),
        "venue_spin_bias": float(item["spin_bias"]),
        "venue_chase_bias": float(item["chase_bias"]),
    }


def _training_samples(matches: pd.DataFrame, seed: int = 909) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for row in matches.itertuples(index=False):
        won_by_chaser = row.winner == row.chase_team
        for progress in (0.28, 0.52, 0.76):
            overs = float(np.clip(progress * 20 + rng.normal(0, 0.6), 3.0, 19.4))
            score_expectation = row.second_innings_runs * (overs / 20)
            pressure = (row.first_innings_runs + 1 - row.second_innings_runs) * (overs / 20) * 0.22
            current_score = int(np.clip(score_expectation + pressure + rng.normal(0, 9), 12, row.first_innings_runs + 18))
            wickets_lost = int(np.clip(rng.normal(overs * 0.32 + (not won_by_chaser) * 1.2, 1.2), 0, 9))
            target = int(row.first_innings_runs + 1)
            state = MatchState(
                batting_team=row.chase_team,
                bowling_team=row.bat_first,
                venue=row.venue,
                target=target,
                current_score=current_score,
                wickets_lost=wickets_lost,
                overs=round(overs, 1),
                season=int(row.season),
            )
            rows.append({**state_to_features(state), "won": int(won_by_chaser)})
    return pd.DataFrame(rows)


def state_to_features(state: MatchState) -> dict[str, float | int | str]:
    return {
        "season": int(state.season),
        "batting_team": state.batting_team,
        "bowling_team": state.bowling_team,
        "venue": state.venue,
        "target": int(state.target),
        "current_score": int(state.current_score),
        "wickets_lost": int(state.wickets_lost),
        "overs": float(state.overs),
        "balls_remaining": int(state.balls_remaining),
        "required_runs": int(state.required_runs),
        "current_run_rate": float(state.current_run_rate),
        "required_run_rate": float(state.required_run_rate),
        "resources_remaining": float(state.resources_remaining),
        **_venue_features(state.venue),
    }


def _optional_xgboost_classifier():
    try:
        from xgboost import XGBClassifier
    except Exception:
        return None
    return XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.045,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
    )


def _optional_tensorflow_available() -> bool:
    try:
        import tensorflow as tf  # noqa: F401
    except Exception:
        return False
    return True


def _build_estimator(prefer_xgboost: bool = True):
    if prefer_xgboost:
        xgb = _optional_xgboost_classifier()
        if xgb is not None:
            return xgb, "XGBoostClassifier"
    return GradientBoostingClassifier(random_state=42), "GradientBoostingClassifier"


@lru_cache(maxsize=2)
def train_match_predictor(prefer_xgboost: bool = True) -> ModelBundle:
    matches = load_matches()
    train_df = _training_samples(matches)
    features = train_df.drop(columns=["won"])
    target = train_df["won"]

    categorical = ["batting_team", "bowling_team", "venue"]
    numeric = [column for column in features.columns if column not in categorical]
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", StandardScaler(), numeric),
        ]
    )
    estimator, algorithm = _build_estimator(prefer_xgboost=prefer_xgboost)
    model = Pipeline([("preprocess", preprocessor), ("model", estimator)])

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.22, random_state=42, stratify=target
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics: dict[str, float | str] = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 3),
        "log_loss": round(float(log_loss(y_test, probabilities)), 3),
        "samples": float(len(train_df)),
        "tensorflow_available": str(_optional_tensorflow_available()),
    }
    return ModelBundle(model=model, metrics=metrics, algorithm=algorithm)


def predict_win_probability(state: MatchState, bundle: ModelBundle | None = None) -> dict[str, float | str]:
    if bundle is None:
        bundle = train_match_predictor()
    frame = pd.DataFrame([state_to_features(state)])
    batting_probability = float(bundle.model.predict_proba(frame)[0, 1])
    bowling_probability = 1 - batting_probability
    pressure = state.required_run_rate - max(state.current_run_rate, 0.01)
    return {
        "batting_team": state.batting_team,
        "bowling_team": state.bowling_team,
        "batting_win_probability": round(batting_probability, 4),
        "bowling_win_probability": round(bowling_probability, 4),
        "pressure_index": round(float(np.clip(50 + pressure * 7 + state.wickets_lost * 3, 0, 100)), 2),
        "algorithm": bundle.algorithm,
    }


def scenario_grid(
    batting_team: str,
    bowling_team: str,
    venue: str,
    target: int,
    current_score: int,
    wickets_lost: int,
    season: int = 2024,
) -> pd.DataFrame:
    bundle = train_match_predictor()
    rows = []
    for overs in np.arange(5, 20, 1):
        state = MatchState(
            batting_team=batting_team,
            bowling_team=bowling_team,
            venue=venue,
            target=target,
            current_score=int(current_score + max(0, overs - 10) * 7),
            wickets_lost=min(9, wickets_lost + max(0, int((overs - 10) // 4))),
            overs=float(overs),
            season=season,
        )
        rows.append({**state_to_features(state), **predict_win_probability(state, bundle)})
    return pd.DataFrame(rows)


def train_auxiliary_model_report(players: pd.DataFrame) -> dict[str, str]:
    """Report optional model readiness for the requested ML stack."""
    report = {
        "scikit_learn": "active",
        "xgboost": "active" if _optional_xgboost_classifier() is not None else "optional dependency not installed",
        "tensorflow": "active" if _optional_tensorflow_available() else "optional dependency not installed",
        "player_form_model": "RandomForestRegressor-ready feature matrix",
    }
    if len(players) > 10:
        x = players[["runs", "wickets", "strike_rate", "economy", "credits"]].fillna(0)
        y = players["fantasy_points"].fillna(0)
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(x, pd.qcut(y.rank(method="first"), q=3, labels=False))
        report["player_form_classifier_features"] = ", ".join(x.columns)
    return report
