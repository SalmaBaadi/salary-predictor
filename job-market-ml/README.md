# Job Market ML — prédire le salaire et les compétences clés d'une offre d'emploi

Projet de bout en bout (données → modèle → app web) pensé pour un CV.

## Objectif
À partir du texte d'une offre d'emploi :
1. **Régression** : prédire la fourchette de salaire.
2. **Extraction** : lister les compétences demandées (NLP).
3. **App Streamlit** : coller une offre, obtenir salaire estimé + compétences.

## Plan (3 à 4 semaines)
| Étape | Contenu | Livrable |
|---|---|---|
| 1. Données | Dataset Kaggle "Data Science Job Salaries" ou "Job postings" ; nettoyage | `notebooks/01_eda.ipynb` |
| 2. Baseline | TF-IDF + Ridge / RandomForest, validation croisée | `src/train.py` |
| 3. Amélioration | Embeddings (sentence-transformers), XGBoost, tuning Optuna | comparaison de modèles |
| 4. Explicabilité | SHAP : quels mots font monter le salaire | graphiques dans le README |
| 5. App | Streamlit + déploiement (Streamlit Cloud / HF Spaces) | lien public |
| 6. Qualité | Tests, GitHub Actions, MLflow ou DVC | repo propre |

## Structure
```
data/        données brutes (non versionnées)
notebooks/   exploration
src/         code de préparation, entraînement, inférence
app/         application Streamlit
models/      modèles sauvegardés
```

## Comment le présenter sur le CV
- *Développé un pipeline ML de bout en bout (NLP + régression) prédisant le salaire à partir d'offres d'emploi ; MAE de X €, déployé via Streamlit.*
- Mets le lien GitHub + démo en ligne, et des chiffres (métrique, taille du dataset).

## Installation
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
