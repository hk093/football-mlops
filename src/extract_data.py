import sqlite3
import pandas as pd
import os

def extract_match_data(db_path, output_path):
    """
    Extrait les données de matchs de la base de données SQLite.
    """
    # Rendre le chemin relatif au script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(script_dir, '..', 'data', 'database.sqlite')
    conn = sqlite3.connect(db_path)

    # Query pour extraire les données pertinentes
    query = """
    SELECT m.date, ht.team_long_name as home_team, at.team_long_name as away_team,
           m.home_team_goal, m.away_team_goal
    FROM Match m
    JOIN Team ht ON m.home_team_api_id = ht.team_api_id
    JOIN Team at ON m.away_team_api_id = at.team_api_id
    WHERE m.date IS NOT NULL
    ORDER BY m.date
    """

    df = pd.read_sql_query(query, conn)
    conn.close()

    # Créer la colonne cible 'result'
    df['result'] = df.apply(lambda row: 2 if row['home_team_goal'] > row['away_team_goal'] else (0 if row['home_team_goal'] < row['away_team_goal'] else 1), axis=1)

    df.to_csv(output_path, index=False)
    print(f"Données extraites et sauvegardées dans {output_path}")

if __name__ == "__main__":
    # Le output_path relatif au script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, '..', 'data', 'prepared_match_data.csv')
    extract_match_data('dummy', output_path)