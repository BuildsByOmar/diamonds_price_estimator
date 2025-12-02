# Diamonds Price Estimator

Projet de prédiction du prix des diamants avec Machine Learning.

## Description

Ce projet utilise un modèle d'arbre de décision pour estimer le prix d'un diamant en fonction de ses caractéristiques.

## Modèle

**DecisionTreeRegressor** avec profondeur maximale de 15.

## Performances

- **MAE** : $334.82
- **RMSE** : $669.67

Le modèle se trompe en moyenne de $335 sur le prix prédit.

## Prédictions des diamants du TP

### Diamant 001
- Caractéristiques : 0.27 carat, Ideal, H, VVS1
- **Prix estimé : $362.00**

### Diamant 002
- Caractéristiques : 0.51 carat, Good, D, VVS2
- **Prix estimé : $3,017.00**

## Pourquoi un arbre de décision ?

- Facile à comprendre
- Gère bien les variables numériques et catégorielles
- Pas besoin de beaucoup de préparation des données
- Bon pour apprendre le machine learning

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python main.py
```

## Fichiers

- `diamonds.csv` : données des diamants
- `main.py` : script pour faire des prédictions
- `diamonds-price-estimator.joblib` : modèle entraîné
- `requirements.txt` : dépendances Python
