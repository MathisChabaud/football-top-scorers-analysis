"""
What the scraper does when a league and season cannot be read, with a fake Understat.

The real one is down, so this code cannot be run: these tests are its only check.
"""

import pandas as pd
import pytest
from understatapi.exceptions import InvalidMatch

from src.core.config import LAST_3_SEASONS, LEAGUES, TEAM_ID_MAPPING_JSON, TEAM_METRICS_JSON
from src.pipeline import data
from src.scraping import understat

PAIRS = [(league, season) for league in LEAGUES for season in LAST_3_SEASONS]


# Each league and season has a single match, whose id says where it comes from: "EPL-2025"
def fake_league_matches(league, season):
    return pd.DataFrame([{"id": f"{league}-{season}", "isResult": True}])


def fake_match_data(match_id):
    league, season = match_id.split("-")

    return pd.DataFrame([{
        "id": match_id, "date": f"{season}-08-20", "league": league, "season": season,
        "h": "1", "a": "2", "team_h": "Reds", "team_a": "Blues",
        "h_goals": "2", "a_goals": "1", "h_xg": "1.5", "a_xg": "0.5",
    }])


@pytest.fixture
def written(monkeypatch):
    """The files create_team_mappings writes, as {name: content}. No network, no disk, no pause."""

    files = {}
    monkeypatch.delattr(understat, "UnderstatClient")  # any call to the real site fails
    monkeypatch.setattr(understat, "get_league_matches", fake_league_matches)
    monkeypatch.setattr(understat, "get_match_data", fake_match_data)
    monkeypatch.setattr(understat.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(data, "save_dict_json", lambda dictionary, name: files.update({name: dictionary}))

    return files


def make_match_fail(monkeypatch, pair, error, times):
    """The match of this league and season raises an error the first `times` times it is asked for."""

    calls = []

    def get_match_data(match_id):
        if match_id == "-".join(pair) and len(calls) < times:
            calls.append(match_id)
            raise error
        return fake_match_data(match_id)

    monkeypatch.setattr(understat, "get_match_data", get_match_data)


def metrics_keys(pairs):
    return {f"{league}-{season}_{team_id}" for league, season in pairs for team_id in ("1", "2")}


# An incomplete all_team_metrics_before_match.json would replace the only good copy.
# The first pair is a case of its own: there is no previous one to mistake it for.
@pytest.mark.parametrize("pair", [PAIRS[0], PAIRS[1]], ids=["first pair", "second pair"])
@pytest.mark.parametrize("error, raised", [
    (InvalidMatch("rate limit", "1"), RuntimeError),
    (KeyError("id"), KeyError),
], ids=["out of retries", "other error"])
def test_a_failing_pair_stops_the_scrape_before_any_write(monkeypatch, written, pair, error, raised):
    make_match_fail(monkeypatch, pair, error, times=3)

    with pytest.raises(raised):
        data.create_team_mappings()

    assert written == {}


def test_a_rate_limit_that_ends_loses_nothing(monkeypatch, written):
    make_match_fail(monkeypatch, PAIRS[1], InvalidMatch("rate limit", "1"), times=2)

    data.create_team_mappings()

    assert written[TEAM_ID_MAPPING_JSON] == {"Reds": "1", "Blues": "2"}
    assert set(written[TEAM_METRICS_JSON]) == metrics_keys(PAIRS)


def test_a_season_without_completed_match_is_skipped(monkeypatch, written):
    # Mid-August: some leagues have started, this one only has fixtures. Not a failure.
    def get_league_matches(league, season):
        return fake_league_matches(league, season).assign(isResult=(league, season) != PAIRS[1])

    monkeypatch.setattr(understat, "get_league_matches", get_league_matches)

    data.create_team_mappings()

    assert set(written[TEAM_METRICS_JSON]) == metrics_keys(PAIRS) - metrics_keys([PAIRS[1]])
