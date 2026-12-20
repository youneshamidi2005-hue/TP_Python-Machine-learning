# TP_Python-Machine-learning
Travaux pratiques Python
# -*- coding: utf-8 -*-
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import stats
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# CHARGEMENT DES DONNÉES
# ==============================
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["MedHouseVal"] = data.target

colonnes = list(df.columns)   # les 9 colonnes d'origine

# ##############################
# NIVEAU DÉBUTANT
# ##############################

print("========== NIVEAU DÉBUTANT ==========")

# --- 1. Exploration basique ---
print("Nombre de lignes et de colonnes :", df.shape)

print("\nNoms des colonnes :")
print(colonnes)

print("\nTypes de données :")
print(df.dtypes)

print("\nValeurs manquantes par colonne :")
print(df.isnull().sum())

# --- 2. Statistiques descriptives ---
print("\nMoyenne du prix :", df["MedHouseVal"].mean())
print("Âge moyen des maisons :", df["HouseAge"].mean())

print("\nValeurs minimales :")
print(df.min())
print("\nValeurs maximales :")
print(df.max())

print("\nÉcart-type :")
print(df.std())

# --- 3. Visualisation simple ---
# (a) Histogramme des prix
plt.hist(df["MedHouseVal"], bins=30)
plt.title("Distribution des prix des maisons")
plt.xlabel("Prix médian (en centaines de milliers de $)")
plt.ylabel("Nombre de quartiers")
plt.show()

# (b) Boxplot de chaque variable
df.plot(kind="box", subplots=True, layout=(3, 3), figsize=(12, 9))
plt.suptitle("Boxplot de chaque variable")
plt.tight_layout()
plt.show()

# (c) Répartition géographique
plt.scatter(df["Longitude"], df["Latitude"], s=1)
plt.title("Répartition géographique des maisons")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()

# ##############################
# NIVEAU INTERMÉDIAIRE
# ##############################

print("\n========== NIVEAU INTERMÉDIAIRE ==========")

# --- 1. Analyse des relations ---
# (a) Corrélation entre toutes les variables
print("Matrice de corrélation :")
print(df.corr())

# (b) Les 3 features les plus corrélées avec le prix
correlation_prix = df.corr()["MedHouseVal"].drop("MedHouseVal")
print("\nCorrélation avec le prix (triée) :")
print(correlation_prix.abs().sort_values(ascending=False))

top3 = correlation_prix.abs().sort_values(ascending=False).head(3)
print("\nLes 3 features les plus corrélées avec le prix :")
print(list(top3.index))

# (c) Scatter plots entre le prix et ces 3 features
for colonne in top3.index:
    plt.scatter(df[colonne], df["MedHouseVal"], s=1)
    plt.title("Prix en fonction de " + colonne)
    plt.xlabel(colonne)
    plt.ylabel("MedHouseVal")
    plt.show()

# --- 2. Analyse des distributions ---
# (a) Normalité : histogrammes + test statistique
df[colonnes].hist(bins=30, figsize=(12, 9))
plt.tight_layout()
plt.show()

print("\nTest de normalité (p-value < 0.05 : pas normale) :")
for colonne in colonnes:
    stat, p = stats.normaltest(df[colonne])
    print(colonne, "p-value =", p)

# (b) Skewness (asymétrie)
print("\nSkewness de chaque variable :")
print(df[colonnes].skew())

# (c) Variables qui nécessitent une transformation (|skewness| > 1)
asymetrie = df[colonnes].skew()
print("\nVariables à transformer :")
print(asymetrie[asymetrie.abs() > 1])

# --- 3. Filtrage et agrégation ---
# (a) Maisons dont le prix est supérieur à la moyenne
moyenne_prix = df["MedHouseVal"].mean()
chers = df[df["MedHouseVal"] > moyenne_prix]
print("\nMaisons plus chères que la moyenne :")
print(chers.head())
print("Nombre de quartiers :", len(chers))

# (b) Grouper par région (selon la latitude) et calculer le prix moyen
df["Region"] = pd.cut(df["Latitude"],
                      bins=[32, 35, 38, 42],
                      labels=["Sud", "Centre", "Nord"])
prix_par_region = df.groupby("Region")["MedHouseVal"].mean()
print("\nPrix moyen par région :")
print(prix_par_region)

# (c) Zones les plus chères et les moins chères
print("\nRégions classées de la plus chère à la moins chère :")
print(prix_par_region.sort_values(ascending=False))

df["Zone"] = df["Latitude"].round(0).astype(str) + " / " + df["Longitude"].round(0).astype(str)
prix_par_zone = df.groupby("Zone")["MedHouseVal"].mean().sort_values(ascending=False)

print("\n5 zones les plus chères :")
print(prix_par_zone.head())
print("\n5 zones les moins chères :")
print(prix_par_zone.tail())

# ##############################
# NIVEAU AVANCÉ
# ##############################

print("\n========== NIVEAU AVANCÉ ==========")

# --- 1. Détection d'anomalies ---
# (a) Méthode IQR
print("Outliers selon la méthode IQR :")
for col in colonnes:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    borne_basse = Q1 - 1.5 * IQR
    borne_haute = Q3 + 1.5 * IQR
    outliers = df[(df[col] < borne_basse) | (df[col] > borne_haute)]
    print(col, ":", len(outliers), "outliers")

# (b) Z-score de chaque variable
zscore = (df[colonnes] - df[colonnes].mean()) / df[colonnes].std()
print("\nAperçu des Z-scores :")
print(zscore.head())

print("\nNombre de valeurs avec |Z-score| > 3 :")
print((zscore.abs() > 3).sum())

# (c) Stratégie : remplacer les valeurs extrêmes par les bornes IQR
df_propre = df[colonnes].copy()
for col in colonnes:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df_propre[col] = df[col].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

print("\nMax de AveOccup avant :", df["AveOccup"].max())
print("Max de AveOccup après :", df_propre["AveOccup"].max())

# --- 2. Création de features ---
# (a) Ratio prix/surface (pas de surface : on utilise le nombre de pièces)
df["Prix_par_piece"] = df["MedHouseVal"] / df["AveRooms"]
print("\nRatio prix/pièce :")
print(df["Prix_par_piece"].describe())

# (b) Discrétisation des variables continues
df["Cat_revenu"] = pd.qcut(df["MedInc"], 3, labels=["Faible", "Moyen", "Élevé"])
df["Cat_age"] = pd.cut(df["HouseAge"], bins=[0, 15, 30, 60],
                       labels=["Récent", "Moyen", "Ancien"])
print("\nPrix moyen selon la catégorie de revenu :")
print(df.groupby("Cat_revenu")["MedHouseVal"].mean())
print("\nPrix moyen selon la catégorie d'âge :")
print(df.groupby("Cat_age")["MedHouseVal"].mean())

# (c) Nouvelles features pertinentes
df["Pieces_par_personne"] = df["AveRooms"] / df["AveOccup"]
df["Ratio_chambres"] = df["AveBedrms"] / df["AveRooms"]
df["Revenu_par_personne"] = df["MedInc"] / df["AveOccup"]

print("\nCorrélation des nouvelles features avec le prix :")
print(df[["Pieces_par_personne", "Ratio_chambres",
          "Revenu_par_personne", "MedHouseVal"]].corr()["MedHouseVal"])

# --- 3. Analyse approfondie ---
# (a) Impact de la localisation sur les prix
df["Dist_LA"] = ((df["Latitude"] - 34.05) ** 2 + (df["Longitude"] + 118.24) ** 2) ** 0.5
df["Dist_SF"] = ((df["Latitude"] - 37.77) ** 2 + (df["Longitude"] + 122.42) ** 2) ** 0.5
df["Dist_ville"] = df[["Dist_LA", "Dist_SF"]].min(axis=1)

print("\nCorrélation avec le prix :")
print("Latitude  :", df["Latitude"].corr(df["MedHouseVal"]))
print("Longitude :", df["Longitude"].corr(df["MedHouseVal"]))
print("Distance à la grande ville la plus proche :",
      df["Dist_ville"].corr(df["MedHouseVal"]))

plt.scatter(df["Longitude"], df["Latitude"], s=1, c=df["MedHouseVal"], cmap="jet")
plt.colorbar(label="Prix médian")
plt.title("Localisation et prix")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()

# (b) Interactions entre variables
plt.matshow(df[colonnes].corr(), cmap="coolwarm")
plt.colorbar()
plt.xticks(range(len(colonnes)), colonnes, rotation=90)
plt.yticks(range(len(colonnes)), colonnes)
plt.title("Matrice de corrélation", pad=20)
plt.show()

df["Revenu_x_Pieces"] = df["MedInc"] * df["AveRooms"]
df["Revenu_x_Age"] = df["MedInc"] * df["HouseAge"]
print("\nCorrélation des interactions avec le prix :")
print(df[["Revenu_x_Pieces", "Revenu_x_Age", "MedHouseVal"]].corr()["MedHouseVal"])

# (c) PCA (analyse en composantes principales)
X = df[data.feature_names]                 # les 8 variables, sans le prix
X_standard = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
composantes = pca.fit_transform(X_standard)

print("\nVariance expliquée par chaque composante :")
print(pca.explained_variance_ratio_)
print("Variance totale expliquée :", pca.explained_variance_ratio_.sum())

plt.scatter(composantes[:, 0], composantes[:, 1], s=1, c=df["MedHouseVal"], cmap="jet")
plt.colorbar(label="Prix médian")
plt.title("PCA : composante 1 et composante 2")
plt.xlabel("Composante 1")
plt.ylabel("Composante 2")
plt.show()

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from scipy import stats
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------- Données et préparation (TAF 2) ----------
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["MedHouseVal"] = data.target

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- 4.4 Exercice 1 : comparaison des scalers ----------
print("Comparaison des scalers :")
for nom, sc in [("Standard", StandardScaler()),
                ("MinMax", MinMaxScaler()),
                ("Robust", RobustScaler())]:
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_test)
    m = LinearRegression().fit(Xtr, y_train)
    print(nom, "R2 =", r2_score(y_test, m.predict(Xte)))

# ---------- 4.4 Exercice 2 : validation de la normalisation ----------
print("\nMoyenne :", X_train_scaled.mean(axis=0).round(2))
print("Écart-type :", X_train_scaled.std(axis=0).round(2))

# ---------- 4.4 Exercice 3 : pipeline ----------
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("modele", LinearRegression())
])

# ---------- TAF 3 : entraînement ----------
model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"\nMean Squared Error: {mse}")
print(f"R^2 Score: {r2}")
print(f"Mean Absolute Error: {mae}")

# ---------- 5.2 Coefficients ----------
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})
print("\nCoefficients du modèle :")
print(coefficients.sort_values(by="Coefficient", ascending=False))

# ---------- 5.2 Prédictions vs réalité ----------
plt.scatter(y_test, y_pred, s=2)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r--")
plt.xlabel("Prix Réels")
plt.ylabel("Prix Prédits")
plt.title("Comparaison Prédictions vs Réalité")
plt.show()

# ---------- 5.3 Résidus ----------
residus = y_test - y_pred
plt.hist(residus, bins=30)
plt.title("Distribution des Résidus")
plt.xlabel("Erreur de Prédiction")
plt.ylabel("Fréquence")
plt.show()

_, p_value = stats.normaltest(residus)
print(f"P-value du test de normalité: {p_value}")

# ---------- 5.3.1 Validation croisée (avec pipeline : pas de leakage) ----------
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2")
print(f"\nScores CV: {cv_scores}")
print(f"Score moyen: {cv_scores.mean()}")
print(f"Écart-type: {cv_scores.std()}")

# ---------- 5.3.1 Analyse de sensibilité ----------
for i, feature in enumerate(X.columns):
    impact = abs(model.coef_[i] * X_train_scaled[:, i].std())
    print(f"Impact de {feature}: {impact}")

# ---------- 5.3.1 Intervalle de confiance par bootstrap ----------
scores = []
for i in range(1000):
    X_boot, y_boot = resample(X_train_scaled, y_train)
    m = LinearRegression().fit(X_boot, y_boot)
    scores.append(m.score(X_test_scaled, y_test))

print(f"Intervalle de confiance R2 : "
      f"[{np.percentile(scores, 2.5):.3f}, "
      f"{np.percentile(scores, 97.5):.3f}]")
