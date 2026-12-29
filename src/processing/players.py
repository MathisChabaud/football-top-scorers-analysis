from src.core.config import LEAGUE_MAPPING


def build_clean_players_dataset(df_players):
    """
    Cleans the raw player dataset for use in the dashboard.
    """

    df = df_players.copy()

    # Map league codes to full names
    df["league"] = df["league"].map(LEAGUE_MAPPING)
    # Delete unnecessary columns
    df = df.drop(["xG", "xA", "shots", "key_passes", "yellow_cards", "red_cards",
                   "position", "npxG", "xGChain", "xGBuildup"], axis=1)
    # Sort dataset
    df = df.sort_values(
        ["season", "goals"],
        ascending=[False, False]
    )
    # Rename columns
    df = df.rename(columns={
        "player_name": "player",
        "team_title": "team"
    })

    return df
