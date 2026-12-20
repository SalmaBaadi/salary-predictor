import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

DATA_PATH = "data/ds_salaries-selected-columns.csv"


def build_model(data_path=DATA_PATH):
    """Charge les données, entraîne le modèle et renvoie (modèle, infos, métriques)."""
    df = pd.read_csv(data_path)
    df = df.drop(columns=["salary", "salary_currency", "Unnamed: 0", "salary_group"], errors="ignore")

    # Regrouper les job_title rares
    counts = df["job_title"].value_counts()
    rares = counts[counts < 5].index
    df["job_title"] = df["job_title"].replace(rares, "Other")

    # Cible en log
    y = np.log1p(df["salary_in_usd"])
    X = df.drop(columns=["salary_in_usd"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])

    model = Pipeline([
        ("prep", preprocessor),
        ("reg", RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42)),
    ])
    model.fit(X_train, y_train)

    pred = np.expm1(model.predict(X_test))
    y_true = np.expm1(y_test)
    metrics = {
        "mae": mean_absolute_error(y_true, pred),
        "r2": r2_score(y_true, pred),
    }

    infos = {
        "colonnes": X.columns.tolist(),
        "job_titles": sorted(df["job_title"].unique()),
        "residences": sorted(df["employee_residence"].unique()),
    }
    return model, infos, metrics
