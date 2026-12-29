def rank_top_scorers(df_players, top_n):
    """
    Rank the top_n scorers over all the rows received: the caller selects the seasons and the leagues.
    The columns are those of all_players_data_clean.csv, one row per player, league and season.
    The scraper chooses the top 50 of the project with it: a new rule changes the next scrape too.
    """

    # Oldest season first, so that "last" is the club of the latest one
    df_players = df_players.sort_values(["season", "goals"])

    ranking = df_players.groupby(["id", "player"]).agg(
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        matches=("games", "sum"),
        minutes=("time", "sum"),
        team=("team", "last")
    ).reset_index()

    # Several clubs in the same season are given as "A,B": we keep the second. Understat lists
    # them in alphabetical order, so it is not always the last club
    ranking["team"] = ranking["team"].apply(lambda x: x.split(",")[1].strip() if "," in x else x)

    ranking = ranking.sort_values(["goals", "assists"], ascending=[False, False]).head(top_n)
    ranking["rank"] = range(1, len(ranking) + 1)
    ranking["min/goal"] = ranking["minutes"] / ranking["goals"]

    return ranking
