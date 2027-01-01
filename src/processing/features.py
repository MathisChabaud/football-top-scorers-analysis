import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from src.core.config import ID_COLUMNS, LEAGUES, MIN_PER_GOAL_FALLBACK

# One-hot columns of the league, in the order of LEAGUES
LEAGUE_COLUMNS = [f"league_{league}" for league in LEAGUES]


def map_player_team_id(df_matches_goals, team_mapping):
    """
    Map player team names to team IDs using the provided team_mapping.
    Handles cases where player_team may contain multiple teams (e.g., 'team1,team2').
    """

    def get_team_id(row):
        player_team = row['player_team']
        
        # Handle missing player team
        if pd.isna(player_team):
            return None
        
        # Simple case: player_team is a single team name
        if ',' not in str(player_team):
            return team_mapping.get(player_team)
        
        # Case: 'team1,team2'
        teams = str(player_team).split(',')
        team1 = teams[0].strip()
        team2 = teams[1].strip() if len(teams) > 1 else None
        
        # Check if team1 matches either home or away team
        if team1 == row['h_team'] or team1 == row['a_team']:
            return team_mapping.get(team1)
        
        # Check if team2 matches either home or away team
        if team2 and (team2 == row['h_team'] or team2 == row['a_team']):
            return team_mapping.get(team2)
        
        # Fallback: take team1
        return team_mapping.get(team1)
    
    df_matches_goals['player_team_id'] = df_matches_goals.apply(get_team_id, axis=1)

    return df_matches_goals


def create_features_dataset(df_matches_goals, team_mapping, team_metrics):
    """
    Create a dataset with features for each top 50 player's match.
    It only holds what was known before each match. The features that compare the player with their
    usual delay are added later, by add_delay_features: they depend on the date of the evaluation.

    team_mapping: dict, {team name: team id}.
    team_metrics: dict, {"matchid_teamid": cumulative metrics of this team before this match}.
    """

    df_matches_goals = df_matches_goals.copy()

    # cumulated player minutes, goals and xG in last 3 matches
    df_match_totals = df_matches_goals.groupby(['player_id', 'match_id', 'date']).agg(total_time=('time', 'last'), total_goals=('goals', 'last'), total_xG=('xG', 'last')).reset_index()
    df_match_totals = df_match_totals.sort_values(['player_id', 'date'])
    df_match_totals['time_last_3_matches'] = (df_match_totals.groupby('player_id')['total_time'].transform(lambda x: x.shift(1).rolling(3, min_periods=1).sum())).fillna(0)
    df_match_totals['goals_last_3_matches'] = (df_match_totals.groupby('player_id')['total_goals'].transform(lambda x: x.shift(1).rolling(3, min_periods=1).sum())).fillna(0)
    df_match_totals['xG_last_3_matches'] = (df_match_totals.groupby('player_id')['total_xG'].transform(lambda x: x.shift(1).rolling(3, min_periods=1).sum())).fillna(0)
    df_matches_goals = df_matches_goals.merge(
        df_match_totals[['player_id', 'match_id', 'time_last_3_matches', 'goals_last_3_matches', 'xG_last_3_matches']],
        on=['player_id', 'match_id'],
        how='left'
    )

    # team_id
    df_matches_goals = map_player_team_id(df_matches_goals, team_mapping)
    #TODO : handle cases where the two player's teams play in the same match.

    # add team features before match, using the dict with all team metrics.
    df_matches_goals['key'] = df_matches_goals['match_id'].astype(str) + '_' + df_matches_goals['player_team_id'].astype(str)

    # add other team features
    df_matches_goals['total_team_matches_before_match'] = df_matches_goals['key'].map(lambda x: team_metrics.get(x, {}).get('total_matches_before_match', None)).astype(int)
    df_matches_goals['total_team_goals_scored_before_match'] = df_matches_goals['key'].map(lambda x: team_metrics.get(x, {}).get('total_goals_scored_before_match', None)).astype(int)
    df_matches_goals['total_team_xg_before_match'] = df_matches_goals['key'].map(lambda x: team_metrics.get(x, {}).get('total_xg_before_match', None))
    df_matches_goals['team_pts_before_match'] = df_matches_goals['key'].map(lambda x: team_metrics.get(x, {}).get('pts_before_match', None)).astype(int)

    # add opponent team features
    df_matches_goals['opponent_team_id'] = df_matches_goals['key'].map(lambda x: team_metrics.get(x, {}).get('opponent_id', None)).astype(int)
    df_matches_goals['opponent_key'] = df_matches_goals['match_id'].astype(str) + '_' + df_matches_goals['opponent_team_id'].astype(str)
    df_matches_goals['total_opponent_matches_before_match'] = df_matches_goals['opponent_key'].map(lambda x: team_metrics.get(x, {}).get('total_matches_before_match', None)).astype(int)
    df_matches_goals['total_opponent_goals_conceded_before_match'] = df_matches_goals['opponent_key'].map(lambda x: team_metrics.get(x, {}).get('total_goals_conceded_before_match', None)).astype(int)
    df_matches_goals['total_opponent_xga_before_match'] = df_matches_goals['opponent_key'].map(lambda x: team_metrics.get(x, {}).get('total_xga_before_match', None))
    df_matches_goals['opponent_clean_sheet_rate_before_match'] = df_matches_goals['opponent_key'].map(lambda x: team_metrics.get(x, {}).get('clean_sheet_rate_before_match', None))
    df_matches_goals['opponent_pts_before_match'] = df_matches_goals['opponent_key'].map(lambda x: team_metrics.get(x, {}).get('pts_before_match', None)).astype(int)

    # target variable
    df_matches_goals['scored'] = np.where(df_matches_goals['goals'] > 0, 1, 0)

    # drop lines where minutes_since_last_goal_before_match is nan (very first matches of players)
    df_matches_goals = df_matches_goals.dropna(subset=['minutes_since_last_goal_before_match'])

    # keep only relevant columns for prediction
    df_matches_goals = df_matches_goals[['match_id', 'date', 'player_id', 'position', 'league', 'h_a', 'minutes_since_last_goal_before_match',
                                        'time_last_3_matches',
                                        'goals_last_3_matches', 'xG_last_3_matches', 'total_team_matches_before_match', 
                                        'team_pts_before_match', 'total_team_goals_scored_before_match', 'total_team_xg_before_match', 
                                        'total_opponent_matches_before_match',  'opponent_pts_before_match', 'total_opponent_goals_conceded_before_match',
                                        'total_opponent_xga_before_match', 'opponent_clean_sheet_rate_before_match', 'scored']]

    # drop duplicates (where a player scores multiple goals in a match)
    df_matches_goals = df_matches_goals.drop_duplicates(ignore_index=True)

    return df_matches_goals    


def add_delay_features(df_features: pd.DataFrame, delay_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Add reliability_score, and delay_score: a z-score, how unusual the current wait is for this player.
    A player missing from delay_stats gets NaN in both.

    delay_stats: one row per player, from compute_delay_stats. To judge a model or a bet, they must
        stop before the first match it is judged on. To predict the next match, they use every match.
    """

    stats = df_features[['player_id']].join(delay_stats.set_index('player_id'), on='player_id')
    delay_score = (df_features['minutes_since_last_goal_before_match'] - stats['avg_delay']) / stats['std_delay']

    # Not at the end of the table: random forest and XGBoost draw columns by their position, so
    # moving these two would be enough to change their predictions
    df_features = df_features.copy()
    position = df_features.columns.get_loc('minutes_since_last_goal_before_match') + 1
    df_features.insert(position, 'reliability_score', stats['reliability_score'])
    df_features.insert(position + 1, 'delay_score', delay_score)

    return df_features


def add_ratio_features(df):
    """
    Add the 8 ratios. When the denominator is 0, a ratio takes a fallback value:
    MIN_PER_GOAL_FALLBACK for the minutes per goal or per xG, 0 for the averages per match.
    """

    df = df.copy()

    df['ratio_min_goals_last_3_matches'] = np.where(
        df['goals_last_3_matches'] > 0,
        df['time_last_3_matches'] / df['goals_last_3_matches'],
        MIN_PER_GOAL_FALLBACK
    )

    df['ratio_min_xg_last_3_matches'] = np.where(
        df['xG_last_3_matches'] > 0,
        df['time_last_3_matches'] / df['xG_last_3_matches'],
        MIN_PER_GOAL_FALLBACK
    )

    df['ratio_pts_match'] = np.where(
        df['total_team_matches_before_match'] > 0,
        df['team_pts_before_match'] / df['total_team_matches_before_match'],
        0
    )

    df['ratio_pts_match_opponent'] = np.where(
        df['total_opponent_matches_before_match'] > 0,
        df['opponent_pts_before_match'] / df['total_opponent_matches_before_match'],
        0
    )

    df['ratio_goals_scored'] = np.where(
        df['total_team_matches_before_match'] > 0,
        df['total_team_goals_scored_before_match'] / df['total_team_matches_before_match'],
        0
    )

    df['ratio_xG'] = np.where(
        df['total_team_matches_before_match'] > 0,
        df['total_team_xg_before_match'] / df['total_team_matches_before_match'],
        0
    )

    df['ratio_goals_conceded_opponent'] = np.where(
        df['total_opponent_matches_before_match'] > 0,
        df['total_opponent_goals_conceded_before_match'] / df['total_opponent_matches_before_match'],
        0
    )

    df['ratio_xga_opponent'] = np.where(
        df['total_opponent_matches_before_match'] > 0,
        df['total_opponent_xga_before_match'] / df['total_opponent_matches_before_match'],
        0
    )

    return df


def prepare_data_for_ml(features_data, skip_ids=True):
    """
    Prepare the features dataset for machine learning by converting categorical features and creating useful ratios.
    Used for training and for prediction: a derived feature added here reaches both.
    """

    features_data = features_data.copy()

    # features preparation : convert categorical features
    features_data['starting'] = np.where(features_data['position'] == 'Sub', 0, 1)
    features_data['h_a'] = np.where(features_data['h_a']=='h', 1, 0)
    # encoding of league with one hot encoding : now one column per league
    # the leagues are given, not learned from the rows : a single row gets all the columns, an unknown league raises an error
    enc = OneHotEncoder(categories=[LEAGUES])
    league_encoded = enc.fit_transform(features_data[['league']])
    league_df = pd.DataFrame(league_encoded.toarray(), columns=LEAGUE_COLUMNS, index=features_data.index)
    df = pd.concat([features_data, league_df], axis=1)

    df = df.drop(columns=['position','league'])

    df = add_ratio_features(df)

    if skip_ids:
        df = df.drop(columns=ID_COLUMNS)

    return df
