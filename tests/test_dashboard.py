"""
Both pages of the dashboard, run without a browser by Streamlit's AppTest.

On hand-made data: data/processed/ does not exist in a fresh clone.
"""

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.core import config
from src.dashboard.formatting import color_delay

APP = config.PROJECT_ROOT / "src" / "dashboard" / "app.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The dashboard on two small files, started from another folder than the repo root."""

    df_players = pd.DataFrame([
        (1, "Player 1", 10, 801, 10, 2, "Reds", 2026, "Premier League"),
        (2, "Player 2", 10, 900, 5, 1, "Blues", 2026, "La Liga"),
        (1, "Player 1", 30, 2700, 20, 5, "Reds", 2025, "Premier League"),
        (2, "Player 2", 30, 2700, 30, 3, "Blues", 2025, "La Liga"),
        (3, "Player 3", 30, 2700, 15, 0, "Greens", 2024, "La Liga"),
    ], columns=["id", "player", "games", "time", "goals", "assists", "team", "season", "league"])

    # Player 2 is exactly at the threshold of the pipeline, player 3 just below
    df_delay = pd.DataFrame([
        ("Player 1", 100.4, 150, 0.9, 0.5),
        ("Player 2", 120.0, 300, config.REL_THR, 1.5),
        ("Player 3", 200.0, 900, config.REL_THR - 0.01, 3.0),
    ], columns=["player", "avg_delay", "actual_delay", "reliability_score", "delay_score"])

    df_players.to_csv(tmp_path / config.CLEAN_PLAYERS_FILE, index=False)
    df_delay.to_csv(tmp_path / config.DELAY_SCORE_FILE, index=False)

    # app.py is executed again at each run, so it reads these values from config
    monkeypatch.setattr(config, "PROCESSED_DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SEASONS", [2026, 2025, 2024])
    monkeypatch.chdir(tmp_path)
    st.cache_data.clear()  # otherwise the files of the previous test are served again

    return AppTest.from_file(str(APP), default_timeout=30).run()


def widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def open_delay_page(app):
    return widget(app.sidebar.radio, "Browsing").set_value("⏳ Delay Score").run()


def test_top_scorers_page(app):
    assert not app.exception

    table = app.dataframe[0].value
    assert table["player"].tolist() == ["Player 1", "Player 2"]
    assert table["min/goal"].tolist() == [81, 180]  # 801 / 10 is rounded up


def test_top_scorers_page_over_two_seasons(app):
    widget(app.sidebar.selectbox, "Number of seasons (cumulative)").set_value(2).run()

    assert not app.exception

    table = app.dataframe[0].value
    assert table["player"].tolist() == ["Player 2", "Player 1"]
    assert table["goals"].tolist() == [35, 30]


@pytest.mark.parametrize("season, choices", [(2026, 3), (2025, 2), (2024, 1)])
def test_seasons_can_be_added_up_to_the_oldest(app, season, choices):
    widget(app.sidebar.selectbox, "Season").set_value(season).run()

    assert not app.exception
    assert len(widget(app.sidebar.selectbox, "Number of seasons (cumulative)").options) == choices


def test_delay_page_starts_with_the_players_kept_by_the_pipeline(app):
    open_delay_page(app)

    assert not app.exception
    assert app.dataframe[0].value["player"].tolist() == ["Player 2", "Player 1"]


def test_reliability_slider_can_return_to_its_default(app):
    slider = widget(open_delay_page(app).sidebar.slider, "Minimum reliability score")

    # The slider only stops at min, min + step, min + 2 * step...
    steps = (config.REL_THR - slider.min) / slider.step
    assert steps == pytest.approx(round(steps))


@pytest.mark.parametrize("delay_score, color", [
    (-1, "green"), (-0.99, "yellow"), (0, "yellow"), (0.01, "orange"), (1, "orange"), (1.01, "red"),
])
def test_each_delay_score_has_its_color(delay_score, color):
    assert color_delay(delay_score) == f"background-color: {color}"
