import pandas as pd
import numpy as np
from src.core.io import save_dict_json


def calculate_team_metrics_global(df_matches):
    """
    Compute global team metrics for each match and team, then cumulative metrics before each match
    Returns a dataframe with one row per team and match, containing both match-level and cumulative metrics
    """

    # Convert columns to numeric
    numeric_cols = ['h_goals', 'a_goals', 'h_xg', 'a_xg']
    for col in numeric_cols:
        df_matches[col] = pd.to_numeric(df_matches[col], errors='coerce')
    
    df_matches = df_matches.sort_values('date')
    all_team_metrics = []
    
    for idx, match in df_matches.iterrows():
        # Home metrics
        home_metrics = {
            'date': match['date'],
            'match_id': match['id'],
            'league': match['league'],
            'season': match['season'],
            'team_id': match['h'],
            'team_name': match['team_h'],
            'h_a': 'h',
            'opponent': match['team_a'],
            'opponent_id': match['a'],
            'goals_scored': match['h_goals'],
            'goals_conceded': match['a_goals'],
            'xg': match['h_xg'] if pd.notna(match['h_xg']) else 0,
            'xga': match['a_xg'] if pd.notna(match['a_xg']) else 0,
            'result': 'win' if match['h_goals'] > match['a_goals'] else 'draw' if match['h_goals'] == match['a_goals'] else 'loss'
        }
        
        # Away metrics
        away_metrics = {
            'date': match['date'],
            'match_id': match['id'],
            'league': match['league'],
            'season': match['season'],
            'team_id': match['a'],
            'team_name': match['team_a'],
            'h_a': 'a',
            'opponent': match['team_h'],
            'opponent_id': match['h'],
            'goals_scored': match['a_goals'],
            'goals_conceded': match['h_goals'],
            'xg': match['a_xg'] if pd.notna(match['a_xg']) else 0,
            'xga': match['h_xg'] if pd.notna(match['h_xg']) else 0,
            'result': 'win' if match['a_goals'] > match['h_goals'] else 'draw' if match['a_goals'] == match['h_goals'] else 'loss'
        }
        
        all_team_metrics.extend([home_metrics, away_metrics])
    
    df_team_metrics = pd.DataFrame(all_team_metrics)
    
    # Convert columns to numeric
    numeric_cols = ['goals_scored', 'goals_conceded', 'xg', 'xga']
    for col in numeric_cols:
        df_team_metrics[col] = pd.to_numeric(df_team_metrics[col], errors='coerce').fillna(0)
    
    df_team_metrics = df_team_metrics.sort_values(['team_id', 'date'])
    
    # === Global Metrics (Cumulative) ===
    df_team_metrics['total_matches'] = df_team_metrics.groupby('team_id').cumcount() + 1
    
    # Count results (using cumsum on booleans)
    df_team_metrics['is_win'] = (df_team_metrics['result'] == 'win').astype(int)
    df_team_metrics['is_draw'] = (df_team_metrics['result'] == 'draw').astype(int)
    df_team_metrics['is_loss'] = (df_team_metrics['result'] == 'loss').astype(int)
    
    df_team_metrics['total_wins'] = df_team_metrics.groupby('team_id')['is_win'].cumsum()
    df_team_metrics['total_draws'] = df_team_metrics.groupby('team_id')['is_draw'].cumsum()
    df_team_metrics['total_losses'] = df_team_metrics.groupby('team_id')['is_loss'].cumsum()
    
    df_team_metrics['pts'] = df_team_metrics['total_wins'] * 3 + df_team_metrics['total_draws']
    df_team_metrics['clean_sheet'] = np.where(df_team_metrics['goals_conceded'] == 0, 1, 0)

    # Cumulative sums for goals, xG, etc.
    df_team_metrics['total_goals_scored'] = df_team_metrics.groupby('team_id')['goals_scored'].cumsum()
    df_team_metrics['total_goals_conceded'] = df_team_metrics.groupby('team_id')['goals_conceded'].cumsum()
    df_team_metrics['total_xg'] = df_team_metrics.groupby('team_id')['xg'].cumsum()
    df_team_metrics['total_xga'] = df_team_metrics.groupby('team_id')['xga'].cumsum()
    df_team_metrics['nb_clean_sheet'] = df_team_metrics.groupby('team_id')['clean_sheet'].cumsum()
    
    # Drop intermediate columns
    drop_cols = ['is_win', 'is_draw', 'is_loss', 'clean_sheet']
    df_team_metrics = df_team_metrics.drop(columns=drop_cols)
    
    return df_team_metrics


def create_team_features_before_match(df_all_team_metrics):
    """
    For each match and team, create features with cumulative metrics before the match (points, goals scored, xG, etc.)
    """

    df_all_team_metrics['pts_before_match'] = df_all_team_metrics.groupby(['team_id', 'season'])['pts'].shift(1).fillna(0).astype(int)
    df_all_team_metrics['total_matches_before_match'] = df_all_team_metrics.groupby(['team_id', 'season'])['total_matches'].shift(1).fillna(0).astype(int)
    df_all_team_metrics['total_goals_scored_before_match'] = df_all_team_metrics.groupby(['team_id', 'season'])['total_goals_scored'].shift(1).fillna(0).astype(int)
    df_all_team_metrics['total_goals_conceded_before_match'] = df_all_team_metrics.groupby(['team_id', 'season'])['total_goals_conceded'].shift(1).fillna(0).astype(int)
    df_all_team_metrics['total_xg_before_match'] = df_all_team_metrics.groupby(['team_id', 'season'])['total_xg'].shift(1).fillna(0)
    df_all_team_metrics['total_xga_before_match'] = df_all_team_metrics.groupby(['team_id', 'season'])['total_xga'].shift(1).fillna(0)
    df_all_team_metrics['clean_sheet_rate_before_match'] = df_all_team_metrics.groupby(['team_id', 'season'])['nb_clean_sheet'].shift(1).fillna(0) / df_all_team_metrics['total_matches_before_match'].replace(0, 1)

    df_all_team_metrics = df_all_team_metrics[['match_id', 'team_id', 'team_name', 'league', 'h_a', 'total_matches_before_match', 
                    'total_goals_scored_before_match', 'total_goals_conceded_before_match', 'total_xg_before_match', 'total_xga_before_match',
                    'clean_sheet_rate_before_match', 'pts_before_match', 'opponent_id']].copy()

    return df_all_team_metrics


def create_dict_team_id_name(df_team_metrics):
    """
    Create a dictionary mapping team names to team IDs from the team metrics dataframe.
    """

    team_name_to_id = df_team_metrics.drop_duplicates(subset='team_name', keep='last').set_index('team_name')['team_id'].to_dict()
    
    save_dict_json(team_name_to_id, "team_id_mapping")

    return team_name_to_id


def create_dict_matchid_teamid_metrics(df_team_metrics_before_match):
    """
    Create a dictionary mapping a composite key of match_id and team_id to the corresponding team metrics before the match.
    """

    # Create composite key
    df_team_metrics_before_match['composite_key'] = df_team_metrics_before_match['match_id'].astype(str) + "_" + df_team_metrics_before_match['team_id'].astype(str)
    
    # Convert to dictionary
    dict_metrics = df_team_metrics_before_match.set_index('composite_key').to_dict(orient='index')
    
    save_dict_json(dict_metrics, "all_team_metrics_before_match")

    return dict_metrics
