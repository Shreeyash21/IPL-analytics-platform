from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .data import TEAM_COLOURS


PLOT_TEMPLATE = "plotly_dark"


def team_wins_chart(team_frame: pd.DataFrame) -> go.Figure:
    latest = team_frame.groupby("team").agg(wins=("wins", "sum"), matches=("matches", "sum")).reset_index()
    latest["win_pct"] = latest["wins"] / latest["matches"] * 100
    latest = latest.sort_values("wins", ascending=False)
    fig = px.bar(
        latest,
        x="team",
        y="wins",
        color="team",
        color_discrete_map=TEAM_COLOURS,
        hover_data=["matches", "win_pct"],
        template=PLOT_TEMPLATE,
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Wins", height=390)
    return fig


def trend_chart(trends: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trends["season"],
            y=trends["avg_first_innings"],
            mode="lines+markers",
            name="1st innings",
            line=dict(color="#22d3ee", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trends["season"],
            y=trends["avg_second_innings"],
            mode="lines+markers",
            name="2nd innings",
            line=dict(color="#f97316", width=3),
        )
    )
    fig.update_layout(template=PLOT_TEMPLATE, height=370, xaxis_title="", yaxis_title="Average score")
    return fig


def venue_heatmap(venue_frame: pd.DataFrame) -> go.Figure:
    z = venue_frame[["avg_first_innings", "avg_second_innings", "chase_win_pct", "spin_bias"]].to_numpy()
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Avg 1st", "Avg 2nd", "Chase %", "Spin bias"],
            y=venue_frame["venue"],
            colorscale="Viridis",
            hoverongaps=False,
        )
    )
    fig.update_layout(template=PLOT_TEMPLATE, height=430, xaxis_title="", yaxis_title="")
    return fig


def toss_chart(toss_frame: pd.DataFrame) -> go.Figure:
    fig = px.area(
        toss_frame,
        x="season",
        y="toss_win_match_win_pct",
        color="toss_decision",
        template=PLOT_TEMPLATE,
        color_discrete_sequence=["#22c55e", "#f97316"],
    )
    fig.update_layout(height=330, yaxis_title="Toss winner won match %", xaxis_title="")
    return fig


def probability_gauge(probability: float, label: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 42}},
            title={"text": label},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#22d3ee"},
                "steps": [
                    {"range": [0, 35], "color": "#451a1a"},
                    {"range": [35, 65], "color": "#42310b"},
                    {"range": [65, 100], "color": "#0f3b2e"},
                ],
                "threshold": {"line": {"color": "#f8cd46", "width": 4}, "thickness": 0.8, "value": 50},
            },
        )
    )
    fig.update_layout(template=PLOT_TEMPLATE, height=280, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def worm_chart(target: int = 182, chase: int = 176, seed: int = 7) -> go.Figure:
    rng = np.random.default_rng(seed)
    overs = np.arange(0, 21)
    first = np.cumsum(np.r_[0, np.clip(rng.normal(target / 20, 2.5, 20), 2, 16)]).round()
    second = np.cumsum(np.r_[0, np.clip(rng.normal(chase / 20, 3.0, 20), 1, 18)]).round()
    first = first / first[-1] * target
    second = second / max(second[-1], 1) * chase
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=overs, y=first, mode="lines+markers", name="Team batting first", line=dict(color="#22d3ee", width=3)))
    fig.add_trace(go.Scatter(x=overs, y=second, mode="lines+markers", name="Chase", line=dict(color="#f97316", width=3)))
    fig.update_layout(template=PLOT_TEMPLATE, height=360, xaxis_title="Overs", yaxis_title="Runs")
    return fig


def manhattan_chart(seed: int = 12) -> go.Figure:
    rng = np.random.default_rng(seed)
    overs = np.arange(1, 21)
    runs = np.clip(rng.normal(8.5, 3.2, 20).round(), 1, 22)
    wickets = rng.choice([0, 0, 0, 1, 1, 2], size=20, p=[0.48, 0.2, 0.12, 0.13, 0.05, 0.02])
    fig = px.bar(x=overs, y=runs, template=PLOT_TEMPLATE, labels={"x": "Over", "y": "Runs"})
    fig.update_traces(marker_color=np.where(wickets > 0, "#ef4444", "#22c55e"))
    for over, run, wicket in zip(overs, runs, wickets):
        if wicket:
            fig.add_annotation(x=over, y=run + 1, text=f"{wicket}W", showarrow=False, font=dict(color="#fca5a5"))
    fig.update_layout(height=350)
    return fig


def wagon_wheel(seed: int = 18) -> go.Figure:
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, 42)
    distances = rng.uniform(0.15, 1.0, 42)
    runs = rng.choice([1, 2, 3, 4, 6], size=42, p=[0.43, 0.22, 0.05, 0.22, 0.08])
    fig = go.Figure()
    theta = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode="lines", line=dict(color="#164e63", width=3), showlegend=False))
    for angle, distance, run in zip(angles, distances, runs):
        color = "#22d3ee" if run < 4 else "#f97316" if run == 4 else "#ef4444"
        fig.add_trace(
            go.Scatter(
                x=[0, np.cos(angle) * distance],
                y=[0, np.sin(angle) * distance],
                mode="lines",
                line=dict(color=color, width=1 + run / 2),
                name=f"{run} run",
                showlegend=False,
            )
        )
    fig.update_xaxes(visible=False, range=[-1.1, 1.1])
    fig.update_yaxes(visible=False, range=[-1.1, 1.1], scaleanchor="x", scaleratio=1)
    fig.update_layout(template=PLOT_TEMPLATE, height=400, margin=dict(l=10, r=10, t=20, b=20))
    return fig


def pitch_map(seed: int = 27) -> go.Figure:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.42, 72)
    y = rng.normal(5.8, 1.4, 72)
    outcome = rng.choice(["dot", "run", "boundary", "wicket"], size=72, p=[0.35, 0.42, 0.15, 0.08])
    color_map = {"dot": "#94a3b8", "run": "#22c55e", "boundary": "#f97316", "wicket": "#ef4444"}
    fig = px.scatter(
        x=x,
        y=y,
        color=outcome,
        color_discrete_map=color_map,
        template=PLOT_TEMPLATE,
        labels={"x": "Line", "y": "Length"},
    )
    fig.add_shape(type="rect", x0=-0.15, x1=0.15, y0=0, y1=8, line=dict(color="#f8cd46"), fillcolor="rgba(248,205,70,0.06)")
    fig.update_layout(height=390, xaxis=dict(range=[-1.5, 1.5]), yaxis=dict(range=[0, 10]))
    return fig


def radar_chart(player_a: pd.Series, player_b: pd.Series) -> go.Figure:
    categories = ["runs", "wickets", "strike_rate", "form_score", "fantasy_points"]
    values_a = [float(player_a.get(category, 0)) for category in categories]
    values_b = [float(player_b.get(category, 0)) for category in categories]
    max_values = [max(a, b, 1) for a, b in zip(values_a, values_b)]
    scaled_a = [value / max_value * 100 for value, max_value in zip(values_a, max_values)]
    scaled_b = [value / max_value * 100 for value, max_value in zip(values_b, max_values)]
    labels = [label.replace("_", " ").title() for label in categories]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=scaled_a + [scaled_a[0]], theta=labels + [labels[0]], fill="toself", name=str(player_a["player"])))
    fig.add_trace(go.Scatterpolar(r=scaled_b + [scaled_b[0]], theta=labels + [labels[0]], fill="toself", name=str(player_b["player"])))
    fig.update_layout(template=PLOT_TEMPLATE, height=390, polar=dict(radialaxis=dict(visible=True, range=[0, 100])))
    return fig
