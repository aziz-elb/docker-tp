"""
train.py — Entraînement du modèle de régression logistique
         sur les Top 6 gènes du dataset colon cancer.
         Sauvegarde le modèle + scaler + métadonnées dans /model (volume partagé).
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
from scipy.stats import pointbiserialr
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, roc_auc_score
)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_PATH   = "/data/colon_cancer_dataset.csv"
MODEL_DIR   = os.getenv("MODEL_DIR", "/app/model")

N_TOP_GENES = 6
TEST_SIZE   = 0.2
RANDOM_SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────
print("[1/5] Chargement des données...")
df = pd.read_csv(DATA_PATH)
if df.columns[0] == '0' or 'Unnamed' in str(df.columns[0]):
    df = df.drop(df.columns[0], axis=1)

le = LabelEncoder()
df['target'] = le.fit_transform(df['Class'])
X_all = df.drop(['Class', 'target'], axis=1)
y_all = df['target']
print(f"    Dataset : {df.shape[0]} échantillons × {X_all.shape[1]} gènes")
print(f"    Classes : {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ─────────────────────────────────────────────
# 2. SÉLECTION DES TOP 6 GÈNES
# ─────────────────────────────────────────────
print(f"\n[2/5] Sélection des Top {N_TOP_GENES} gènes (corrélation point-bisériale)...")
correlations = []
for gene in X_all.columns:
    coef, pval = pointbiserialr(X_all[gene], y_all)
    correlations.append({'Gene': gene, 'Abs_Correlation': abs(coef), 'P_value': pval})

df_corr = pd.DataFrame(correlations).sort_values('Abs_Correlation', ascending=False)
selected_genes = df_corr.head(N_TOP_GENES)['Gene'].tolist()

print(f"    Gènes retenus :")
for i, g in enumerate(selected_genes, 1):
    row = df_corr[df_corr['Gene'] == g].iloc[0]
    print(f"      {i}. {g:15s}  |r| = {row['Abs_Correlation']:.4f}")

X_final = X_all[selected_genes].copy()

# ─────────────────────────────────────────────
# 3. NORMALISATION & SPLIT
# ─────────────────────────────────────────────
print("\n[3/5] Normalisation et split 80/20...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_final)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_all,
    test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_all
)
print(f"    Train : {X_train.shape[0]} | Test : {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 4. ENTRAÎNEMENT
# ─────────────────────────────────────────────
print("\n[4/5] Entraînement de la Régression Logistique...")
model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=RANDOM_SEED)
model.fit(X_train, y_train)

# ─────────────────────────────────────────────
# 5. ÉVALUATION & SAUVEGARDE
# ─────────────────────────────────────────────
print("\n[5/5] Évaluation et sauvegarde...")
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
cm  = confusion_matrix(y_test, y_pred).tolist()
cv_scores = cross_val_score(model, X_scaled, y_all, cv=5, scoring='accuracy')
report    = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)

print(f"\n    ✅ Accuracy   : {acc:.2%}")
print(f"    📈 ROC-AUC    : {auc:.4f}")
print(f"    🔁 CV 5-fold  : {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")
print(f"\n    Rapport détaillé :")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Sauvegarde
with open(f"{MODEL_DIR}/model.pkl",  "wb") as f: pickle.dump(model,  f)
with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f: pickle.dump(scaler, f)
with open(f"{MODEL_DIR}/label_encoder.pkl", "wb") as f: pickle.dump(le, f)

metadata = {
    "selected_genes":   selected_genes,
    "classes":          le.classes_.tolist(),
    "accuracy":         round(acc, 4),
    "roc_auc":          round(auc, 4),
    "cv_mean":          round(float(cv_scores.mean()), 4),
    "cv_std":           round(float(cv_scores.std()),  4),
    "confusion_matrix": cm,
    "classification_report": report,
    "n_train":          int(X_train.shape[0]),
    "n_test":           int(X_test.shape[0]),
}
with open(f"{MODEL_DIR}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n✅ Modèle sauvegardé dans : {MODEL_DIR}/")
print(f"   → model.pkl")
print(f"   → scaler.pkl")
print(f"   → label_encoder.pkl")
print(f"   → metadata.json")
