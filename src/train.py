import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
import mlflow
import mlflow.sklearn
import pickle
import os

def load_data(filepath):
    """
    Charge les données depuis un fichier CSV.
    """
    return pd.read_csv(filepath)

def prepare_data(df, target_col='result'):
    """
    Prépare les données pour l'entraînement.
    """
    # Assumer que 'result' est la colonne cible
    # 0: défaite home, 1: nul, 2: victoire home
    # Supprimer les colonnes non numériques
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    df_clean = df[numeric_cols + [target_col]].dropna()
    X = df_clean[numeric_cols]
    y = df_clean[target_col]
    return X, y

def train_and_log_model(model, model_name, X_train, X_test, y_train, y_test):
    """
    Entraîne le modèle et logue les métriques avec MLflow.
    """
    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')

        # Loguer les paramètres
        if hasattr(model, 'get_params'):
            params = model.get_params()
            for param, value in params.items():
                mlflow.log_param(param, value)

        # Loguer les métriques
        mlflow.log_metric('balanced_accuracy', balanced_acc)
        mlflow.log_metric('f1_macro', f1_macro)

        # Loguer le modèle
        mlflow.sklearn.log_model(model, model_name)

        return balanced_acc, f1_macro

def main():
    # Charger les données
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, '..', 'data', 'features_data.csv')
    df = load_data(data_path)

    # Préparer les données
    X, y = prepare_data(df)

    # Séparation train/test stratifiée
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Modèles à entraîner
    models = {
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
        'RandomForestClassifier': RandomForestClassifier(random_state=42),
        'XGBClassifier': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')
    }

    results = {}

    # Entraîner et loguer chaque modèle
    for name, model in models.items():
        print(f"Entraînement de {name}...")
        balanced_acc, f1_macro = train_and_log_model(model, name, X_train, X_test, y_train, y_test)
        results[name] = {'balanced_accuracy': balanced_acc, 'f1_macro': f1_macro}
        print(f"{name} - Balanced Accuracy: {balanced_acc:.4f}, F1 Macro: {f1_macro:.4f}")

    # Comparer et sélectionner le meilleur modèle basé sur balanced_accuracy
    best_model_name = max(results, key=lambda x: results[x]['balanced_accuracy'])
    best_model = models[best_model_name]

    # Ré-entraîner le meilleur modèle sur tout le dataset si nécessaire, mais ici on garde le modèle entraîné
    # Pour simplicité, on utilise le modèle déjà entraîné

    # Sauvegarder le meilleur modèle
    models_dir = os.path.join(script_dir, '..', 'models')
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'best_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)

    print(f"Meilleur modèle: {best_model_name} sauvegardé dans {model_path}")

    # Résumé des performances
    print("\nRésumé des performances:")
    for name, metrics in results.items():
        print(f"{name}: Balanced Accuracy = {metrics['balanced_accuracy']:.4f}, F1 Macro = {metrics['f1_macro']:.4f}")

if __name__ == "__main__":
    main()