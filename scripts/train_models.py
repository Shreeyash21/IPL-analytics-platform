from __future__ import annotations

from ipl_ai_platform.data import load_players
from ipl_ai_platform.models import train_auxiliary_model_report, train_match_predictor


def main() -> None:
    bundle = train_match_predictor()
    print("Match predictor:", bundle.algorithm)
    print("Metrics:", bundle.metrics)
    print("Auxiliary models:", train_auxiliary_model_report(load_players()))


if __name__ == "__main__":
    main()
