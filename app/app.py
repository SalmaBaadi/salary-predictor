import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Permet d'importer src/model.py, que l'app soit lancée en local ou sur Streamlit Cloud
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))

from model import build_model  # noqa: E402


@st.cache_resource
def charger():
    # Le modèle est entraîné au premier chargement (quelques secondes), puis gardé en mémoire
    return build_model(str(RACINE / "data" / "ds_salaries-selected-columns.csv"))


model, infos, metrics = charger()

st.title("Prédicteur de salaire Data Science")
st.caption(
    f"Random Forest entraîné sur 607 salaires — erreur moyenne d'environ "
    f"{metrics['mae']:,.0f} $ (R² = {metrics['r2']:.2f})."
)

experience = st.selectbox("Niveau d'expérience", ["EN", "MI", "SE", "EX"])
contrat = st.selectbox("Type de contrat", ["FT", "PT", "CT", "FL"])
poste = st.selectbox("Poste", infos["job_titles"])
residence = st.selectbox("Pays de résidence", infos["residences"])
remote = st.selectbox("Télétravail (%)", [0, 50, 100])
annee = st.selectbox("Année", [2020, 2021, 2022])

if st.button("Prédire"):
    profil = pd.DataFrame([{
        "work_year": annee,
        "experience_level": experience,
        "employment_type": contrat,
        "job_title": poste,
        "employee_residence": residence,
        "remote_ratio": remote,
    }])[infos["colonnes"]]
    salaire = np.expm1(model.predict(profil))[0]
    st.success(f"Salaire estimé : {salaire:,.0f} $ par an")
