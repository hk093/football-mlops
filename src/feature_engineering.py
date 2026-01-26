import pandas as pd
import numpy as np

def load_data(filepath):
    """
    Charge les données depuis un fichier CSV.
    """
    return pd.read_csv(filepath)

def calculate_points(row, team_col, goal_col_home, goal_col_away):
    """
    Calcule les points pour une équipe dans un match.
    """
    if row[goal_col_home] > row[goal_col_away]:
        return 3 if team_col == 'home' else 0
    elif row[goal_col_home] < row[goal_col_away]:
        return 0 if team_col == 'home' else 3
    else:
        return 1

def add_team_features(df, team_col, opponent_col, goal_home, goal_away):
    """
    Ajoute les features pour une équipe (home ou away).
    """
    # Créer une colonne pour les points de l'équipe
    df[f'{team_col}_points'] = df.apply(lambda row: calculate_points(row, team_col, goal_home, goal_away), axis=1)

    # Créer une colonne pour goal_diff de l'équipe
    df[f'{team_col}_goal_diff'] = df[goal_home] - df[goal_away] if team_col == 'home' else df[goal_away] - df[goal_home]

    # Créer une colonne pour total_goals
    df[f'{team_col}_total_goals'] = df[goal_home] + df[goal_away]

    # Grouper par équipe et trier par date
    team_data = df.groupby(team_col).apply(lambda x: x.sort_values('date')).reset_index(drop=True)

    # Calculer les moyennes roulantes pour chaque équipe
    def rolling_features(group):
        group = group.sort_values('date')
        group[f'{team_col}_form_last5'] = group[f'{team_col}_points'].shift(1).rolling(window=5, min_periods=1).mean()
        group[f'{team_col}_goal_diff_avg'] = group[f'{team_col}_goal_diff'].shift(1).rolling(window=5, min_periods=1).mean()
        group[f'{team_col}_avg_goals'] = group[f'{team_col}_total_goals'].shift(1).rolling(window=5, min_periods=1).mean()
        return group

    team_data = team_data.groupby(team_col).apply(rolling_features).reset_index(drop=True)

    # Merger les features dans le df original
    df = df.merge(team_data[[team_col, 'date', f'{team_col}_form_last5', f'{team_col}_goal_diff_avg', f'{team_col}_avg_goals']],
                  on=[team_col, 'date'], how='left')

    # Supprimer les colonnes temporaires
    df.drop([f'{team_col}_points', f'{team_col}_goal_diff', f'{team_col}_total_goals'], axis=1, inplace=True)

    return df

def feature_engineering(input_path, output_path):
    """
    Fonction principale pour l'ingénierie des features.
    """
    df = load_data(input_path)

    # Assurer que la date est en datetime
    df['date'] = pd.to_datetime(df['date'])

    # Trier par date
    df = df.sort_values('date').reset_index(drop=True)

    # Ajouter features pour home_team
    df = add_team_features(df, 'home_team', 'away_team', 'home_team_goal', 'away_team_goal')

    # Ajouter features pour away_team
    df = add_team_features(df, 'away_team', 'home_team', 'home_team_goal', 'away_team_goal')

    # Sauvegarder
    df.to_csv(output_path, index=False)
    print("Feature engineering terminé. Données sauvegardées dans", output_path)

if __name__ == "__main__":
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, '..', 'data', 'processed_data.csv')
    output_path = os.path.join(script_dir, '..', 'data', 'features_data.csv')
    feature_engineering(input_path, output_path)