from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import streamlit as st

from ipl_ai_platform.analytics import (
    CommentaryInput,
    IPLChatbot,
    auction_strategy,
    dream11_team,
    generate_commentary,
    historical_trends,
    player_leaderboard,
    player_similarity,
    sentiment_analysis,
    team_performance,
    toss_impact,
    venue_analysis,
)
from ipl_ai_platform.data import SEASONS, TEAMS, VENUES, data_source_info, filtered_matches, load_matches, load_players
from ipl_ai_platform.models import MatchState, predict_win_probability, scenario_grid, train_auxiliary_model_report, train_match_predictor
from ipl_ai_platform.visualizations import (
    manhattan_chart,
    pitch_map,
    probability_gauge,
    radar_chart,
    team_wins_chart,
    toss_chart,
    trend_chart,
    venue_heatmap,
    wagon_wheel,
    worm_chart,
)


st.set_page_config(
    page_title="IPL AI Analytics",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)


CSS = """
<style>
:root {
  --ipl-bg: #071116;
  --ipl-panel: #0d1b22;
  --ipl-border: rgba(148, 163, 184, 0.22);
  --ipl-cyan: #22d3ee;
  --ipl-gold: #f8cd46;
  --ipl-orange: #f97316;
  --ipl-green: #22c55e;
}
.stApp {
  background:
    radial-gradient(circle at top left, rgba(34, 211, 238, 0.12), transparent 32rem),
    linear-gradient(135deg, #061014 0%, #0b161c 46%, #141412 100%);
  color: #e5edf3;
}
section[data-testid="stSidebar"] {
  background: rgba(7, 17, 22, 0.95);
  border-right: 1px solid var(--ipl-border);
}
.ipl-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 1rem 0 0.25rem 0;
}
.ipl-title h1 {
  font-size: clamp(1.6rem, 3vw, 2.65rem);
  letter-spacing: 0;
  margin: 0;
}
.ipl-subtitle {
  color: #aebdcc;
  margin: 0.15rem 0 1rem 0;
  max-width: 72rem;
}
.metric-tile {
  background: linear-gradient(180deg, rgba(13, 27, 34, 0.92), rgba(9, 20, 26, 0.92));
  border: 1px solid var(--ipl-border);
  border-radius: 8px;
  padding: 0.95rem 1rem;
  min-height: 96px;
}
.metric-label {
  color: #94a3b8;
  font-size: 0.79rem;
  text-transform: uppercase;
  letter-spacing: 0.08rem;
}
.metric-value {
  font-size: 1.75rem;
  font-weight: 750;
  color: #f8fafc;
  margin-top: 0.25rem;
}
.metric-note {
  color: #8fa2b4;
  font-size: 0.82rem;
  margin-top: 0.15rem;
}
.section-band {
  border-top: 1px solid var(--ipl-border);
  padding-top: 0.9rem;
  margin-top: 0.75rem;
}
.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  border: 1px solid rgba(34, 211, 238, 0.35);
  color: #bff3fb;
  background: rgba(34, 211, 238, 0.08);
  border-radius: 999px;
  padding: 0.36rem 0.7rem;
  font-size: 0.82rem;
  white-space: nowrap;
}
.captain-callout {
  border: 1px solid rgba(248, 205, 70, 0.28);
  background: rgba(248, 205, 70, 0.08);
  border-radius: 8px;
  padding: 0.85rem 1rem;
}
.small-muted {
  color: #9aaabc;
  font-size: 0.86rem;
}
div[data-testid="stMetricValue"] {
  font-size: 1.8rem;
}
button[kind="primary"] {
  background: #0891b2;
  border: 1px solid rgba(34, 211, 238, 0.4);
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_matches(), load_players()


@st.cache_resource(show_spinner="Training win probability model...")
def get_model():
    return train_match_predictor()


@st.cache_resource(show_spinner=False)
def get_bot():
    return IPLChatbot(load_matches(), load_players())


def metric_tile(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-tile">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


matches, players = get_data()
source = data_source_info()
venues = [item["venue"] for item in VENUES]

with st.sidebar:
    st.header("Control Room")
    season_range = st.slider("Season range", min(SEASONS), max(SEASONS), (2018, 2024))
    team_filter = st.selectbox("Team", ["All Teams"] + TEAMS, index=0)
    venue_filter = st.selectbox("Venue", ["All Venues"] + venues, index=0)
    st.divider()
    st.caption("Model stack")
    bundle = get_model()
    st.write(f"{bundle.algorithm}")
    st.progress(float(bundle.metrics["roc_auc"]))
    st.caption(f"ROC AUC {bundle.metrics['roc_auc']} | Accuracy {bundle.metrics['accuracy']}")
    if source.is_demo_data:
        st.info("Using deterministic local demo data. Drop CSV files into /data to replace it.")

view_matches = filtered_matches(matches, seasons=season_range, team=team_filter, venue=venue_filter)
team_frame = team_performance(view_matches)
venue_frame = venue_analysis(view_matches)
trend_frame = historical_trends(view_matches)
toss_frame = toss_impact(view_matches)

st.markdown(
    """
    <div class="ipl-title">
      <h1>IPL AI Analytics Platform</h1>
      <span class="status-pill">Live model ready</span>
    </div>
    <p class="ipl-subtitle">
      2008-2024 match intelligence, real-time prediction, Dream11 optimization, semantic IPL search, and cricket-specific visual analysis.
    </p>
    """,
    unsafe_allow_html=True,
)

top_a, top_b, top_c, top_d = st.columns(4)
with top_a:
    metric_tile("Matches", f"{len(view_matches):,}", f"{season_range[0]}-{season_range[1]}")
with top_b:
    metric_tile("Avg 1st Innings", f"{view_matches['first_innings_runs'].mean():.1f}", "scoring baseline")
with top_c:
    chase_pct = (view_matches["result_type"].eq("wickets").mean() * 100) if len(view_matches) else 0
    metric_tile("Chase Wins", f"{chase_pct:.1f}%", "venue and toss signal")
with top_d:
    top_team = team_frame.groupby("team")["wins"].sum().sort_values(ascending=False).index[0] if not team_frame.empty else "-"
    metric_tile("Top Team", top_team, "filtered period")

tabs = st.tabs(
    [
        "Command Center",
        "Live Predictor",
        "Dream11 Lab",
        "Visual Lab",
        "Commentary + Chat",
        "Strategy Lab",
    ]
)

with tabs[0]:
    left, right = st.columns([1.1, 0.9])
    with left:
        st.subheader("Team Performance")
        st.plotly_chart(team_wins_chart(team_frame), width="stretch")
    with right:
        st.subheader("Scoring Trend")
        st.plotly_chart(trend_chart(trend_frame), width="stretch")
    heat, toss = st.columns([1.15, 0.85])
    with heat:
        st.subheader("Venue Matrix")
        st.plotly_chart(venue_heatmap(venue_frame), width="stretch")
    with toss:
        st.subheader("Toss Impact")
        st.plotly_chart(toss_chart(toss_frame), width="stretch")
        st.dataframe(
            venue_frame[["venue", "matches", "avg_first_innings", "chase_win_pct"]].head(8),
            width="stretch",
            hide_index=True,
        )

with tabs[1]:
    st.subheader("AI Match Winner Prediction")
    pred_left, pred_mid, pred_right = st.columns([0.95, 0.9, 1.1])
    with pred_left:
        batting_team = st.selectbox("Batting team", TEAMS, index=0, key="pred_bat")
        bowling_options = [team for team in TEAMS if team != batting_team]
        bowling_team = st.selectbox("Bowling team", bowling_options, index=0, key="pred_bowl")
        venue = st.selectbox("Match venue", venues, index=1, key="pred_venue")
        season = st.slider("Prediction season", min(SEASONS), max(SEASONS), 2024)
    with pred_mid:
        target = st.number_input("Target", min_value=1, max_value=300, value=182, step=1)
        current_score = st.number_input("Current score", min_value=0, max_value=300, value=96, step=1)
        wickets_lost = st.slider("Wickets lost", 0, 10, 3)
        overs = st.slider("Overs", 0.1, 20.0, 11.2, step=0.1)
    state = MatchState(
        batting_team=batting_team,
        bowling_team=bowling_team,
        venue=venue,
        target=int(target),
        current_score=int(current_score),
        wickets_lost=int(wickets_lost),
        overs=float(overs),
        season=int(season),
    )
    prediction = predict_win_probability(state, bundle)
    with pred_right:
        st.plotly_chart(
            probability_gauge(float(prediction["batting_win_probability"]), f"{batting_team} win probability"),
            width="stretch",
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("CRR", f"{state.current_run_rate:.2f}")
        c2.metric("RRR", f"{state.required_run_rate:.2f}")
        c3.metric("Pressure", f"{prediction['pressure_index']:.0f}")
    st.markdown('<div class="section-band"></div>', unsafe_allow_html=True)
    scenario = scenario_grid(
        batting_team=batting_team,
        bowling_team=bowling_team,
        venue=venue,
        target=int(target),
        current_score=int(current_score),
        wickets_lost=int(wickets_lost),
        season=int(season),
    )
    scenario_chart = scenario.rename(columns={"batting_win_probability": "Win probability"})
    st.line_chart(scenario_chart.set_index("overs")["Win probability"], height=260)
    st.json({"model": bundle.algorithm, "metrics": bundle.metrics, "latest_prediction": prediction}, expanded=False)

with tabs[2]:
    st.subheader("Dream11 Fantasy Team Generator")
    f1, f2, f3, f4 = st.columns([0.9, 0.9, 1.1, 0.7])
    with f1:
        fantasy_team_a = st.selectbox("Team A", TEAMS, index=0)
    with f2:
        fantasy_team_b = st.selectbox("Team B", [team for team in TEAMS if team != fantasy_team_a], index=0)
    with f3:
        fantasy_venue = st.selectbox("Fantasy venue", venues, index=2)
    with f4:
        budget = st.number_input("Credits", min_value=70.0, max_value=120.0, value=100.0, step=0.5)
    fantasy = dream11_team(players, season_range[1], fantasy_team_a, fantasy_team_b, fantasy_venue, budget)
    lead = fantasy["leadership"]
    lead_col, table_col = st.columns([0.6, 1.4])
    with lead_col:
        st.markdown(
            f"""
            <div class="captain-callout">
              <div class="metric-label">Captain</div>
              <div class="metric-value">{lead.get('captain', '-')}</div>
              <div class="metric-label">Vice Captain</div>
              <div class="metric-value">{lead.get('vice_captain', '-')}</div>
              <div class="small-muted">Credits used: {fantasy['total_credits']} / {budget}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("Differential picks")
        st.dataframe(fantasy["differentials"], hide_index=True, width="stretch")
    with table_col:
        st.dataframe(fantasy["team"], hide_index=True, width="stretch")

with tabs[3]:
    st.subheader("Advanced Cricket Visualizations")
    chart_a, chart_b = st.columns(2)
    with chart_a:
        st.plotly_chart(wagon_wheel(), width="stretch")
    with chart_b:
        st.plotly_chart(pitch_map(), width="stretch")
    chart_c, chart_d = st.columns(2)
    with chart_c:
        st.plotly_chart(manhattan_chart(), width="stretch")
    with chart_d:
        st.plotly_chart(worm_chart(), width="stretch")
    leaders = player_leaderboard(players, season=season_range[1]).reset_index(drop=True)
    p1, p2 = st.columns(2)
    player_a = p1.selectbox("Radar player A", leaders["player"].tolist(), index=0)
    player_b = p2.selectbox("Radar player B", leaders["player"].tolist(), index=1)
    row_a = leaders[leaders["player"] == player_a].iloc[0]
    row_b = leaders[leaders["player"] == player_b].iloc[0]
    st.plotly_chart(radar_chart(row_a, row_b), width="stretch")

with tabs[4]:
    st.subheader("AI Commentary Generator")
    com_a, com_b = st.columns([0.9, 1.1])
    leaders = player_leaderboard(players, season=season_range[1]).reset_index(drop=True)
    with com_a:
        over = st.number_input("Over", min_value=0, max_value=20, value=16)
        ball = st.number_input("Ball", min_value=1, max_value=6, value=4)
        batter = st.selectbox("Batter", leaders["player"].tolist(), index=0)
        bowler = st.selectbox("Bowler", leaders["player"].tolist(), index=6)
        runs = st.select_slider("Runs", options=[0, 1, 2, 3, 4, 6], value=4)
        wicket = st.checkbox("Wicket")
        score = st.number_input("Score", min_value=0, max_value=300, value=148)
        wickets = st.slider("Wickets", 0, 10, 4, key="com_wickets")
        target_for_com = st.number_input("Target for commentary", min_value=0, max_value=320, value=182)
    payload = CommentaryInput(
        over=int(over),
        ball=int(ball),
        batting_team=team_filter if team_filter != "All Teams" else TEAMS[0],
        bowling_team=TEAMS[1],
        batter=batter,
        bowler=bowler,
        runs=int(runs),
        wicket=bool(wicket),
        score=int(score),
        wickets=int(wickets),
        target=int(target_for_com) if target_for_com else None,
    )
    with com_b:
        st.markdown("English")
        st.success(generate_commentary(payload, language="English"))
        st.markdown("Hindi")
        st.info(generate_commentary(payload, language="Hindi"))
        st.markdown('<div class="section-band"></div>', unsafe_allow_html=True)
        st.subheader("IPL Chatbot")
        question = st.text_input("Ask IPL AI", value="Which venues help chasing teams?")
        answer = get_bot().answer(question)
        st.write(answer["answer"])
        st.caption(f"Semantic confidence: {answer['confidence']}")
        with st.expander("Retrieved context"):
            st.json(answer["sources"])

with tabs[5]:
    st.subheader("Player Similarity, Sentiment, and Auction Strategy")
    s1, s2 = st.columns([0.9, 1.1])
    leaders = player_leaderboard(players, season=season_range[1]).reset_index(drop=True)
    with s1:
        selected_player = st.selectbox("Find similar players", leaders["player"].tolist(), index=0)
        st.dataframe(player_similarity(players, selected_player, season=season_range[1]), hide_index=True, width="stretch")
        st.markdown("Model readiness")
        st.json(train_auxiliary_model_report(players), expanded=False)
    with s2:
        budget_left = st.slider("Auction budget remaining", 20.0, 100.0, 60.0, step=5.0)
        st.dataframe(auction_strategy(players, season_range[1], budget_left), hide_index=True, width="stretch")
    st.markdown('<div class="section-band"></div>', unsafe_allow_html=True)
    default_posts = [
        "Kohli is pure class under pressure and that chase was brilliant",
        "The bowling looked expensive after the powerplay",
        "Bumrah wicket changed the match, dominant spell",
    ]
    post_text = st.text_area("Social posts", "\n".join(default_posts), height=120)
    posts = [line.strip() for line in post_text.splitlines() if line.strip()]
    st.dataframe(sentiment_analysis(posts), hide_index=True, width="stretch")
