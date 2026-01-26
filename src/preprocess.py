import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

def load_data(filepath):
    """
    Charge les données depuis un fichier CSV.
    """
    return pd.read_csv(filepath)

def encode_teams(df, team_columns):
    """
    Encode les colonnes d'équipe en utilisant LabelEncoder.
    """
    le = LabelEncoder()
    for col in team_columns:
        df[col] = le.fit_transform(df[col])
    return df

def normalize_features(df, numeric_columns):
    """
    Normalise les features numériques en utilisant StandardScaler.
    """
    scaler = StandardScaler()
    df[numeric_columns] = scaler.fit_transform(df[numeric_columns])
    return df

def handle_missing_data(df):
    """
    Gère les données manquantes en supprimant les lignes avec des valeurs manquantes.
    """
    return df.dropna()

def preprocess_data(input_path, output_path, team_columns=['home_team', 'away_team'], numeric_columns=['goal_diff', 'total_goals']):
    """
    Fonction principale pour le preprocessing des données.
    """
    df = load_data(input_path)
    # Calculer goal_diff et total_goals
    df['goal_diff'] = df['home_team_goal'] - df['away_team_goal']
    df['total_goals'] = df['home_team_goal'] + df['away_team_goal']
    df = encode_teams(df, team_columns)
    df = normalize_features(df, numeric_columns)
    df = handle_missing_data(df)
    df.to_csv(output_path, index=False)
    print("Preprocessing terminé. Données sauvegardées dans", output_path)

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, '..', 'data', 'prepared_match_data.csv')
    output_path = os.path.join(script_dir, '..', 'data', 'processed_data.csv')
    preprocess_data(input_path, output_path)