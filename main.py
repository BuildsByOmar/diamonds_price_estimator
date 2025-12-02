import pandas as pd
import joblib

# Charger le modèle
print("Chargement du modèle...")
model = joblib.load('diamonds-price-estimator.joblib')

# Charger les données
data = pd.read_csv('diamonds.csv')
print(f"Dataset : {len(data)} diamants\n")

# Préparer la fonction pour faire des prédictions
def predire_prix(carat, cut, color, clarity, depth, table, x, y, z):
    # Créer un DataFrame avec les caractéristiques
    diamant = pd.DataFrame({
        'carat': [carat], 'depth': [depth], 'table': [table],
        'x': [x], 'y': [y], 'z': [z],
        'cut': [cut], 'color': [color], 'clarity': [clarity]
    })
    
    # Séparer numérique et catégoriel
    X_num = diamant[['carat', 'depth', 'table', 'x', 'y', 'z']]
    X_cat = pd.get_dummies(diamant[['cut', 'color', 'clarity']])
    
    # Combiner
    X = pd.concat([X_num, X_cat], axis=1)
    
    # Ajouter les colonnes manquantes
    colonnes_attendues = ['carat', 'depth', 'table', 'x', 'y', 'z',
                          'cut_Fair', 'cut_Good', 'cut_Ideal', 'cut_Premium', 'cut_Very Good',
                          'color_D', 'color_E', 'color_F', 'color_G', 'color_H', 'color_I', 'color_J',
                          'clarity_I1', 'clarity_IF', 'clarity_SI1', 'clarity_SI2', 
                          'clarity_VS1', 'clarity_VS2', 'clarity_VVS1', 'clarity_VVS2']
    
    for col in colonnes_attendues:
        if col not in X.columns:
            X[col] = 0
    
    X = X[colonnes_attendues]
    
    # Prédire
    prix = model.predict(X)[0]
    return prix

# Exemple avec 3 diamants du dataset
print("=== EXEMPLES DE PRÉDICTIONS ===\n")
for i in [0, 100, 1000]:
    diamant = data.iloc[i]
    prix_reel = diamant['price']
    prix_predit = predire_prix(
        diamant['carat'], diamant['cut'], diamant['color'], 
        diamant['clarity'], diamant['depth'], diamant['table'],
        diamant['x'], diamant['y'], diamant['z']
    )
    print(f"Diamant {i+1}:")
    print(f"  {diamant['carat']} carat, {diamant['cut']}, {diamant['color']}, {diamant['clarity']}")
    print(f"  Prix réel : ${prix_reel:.2f}")
    print(f"  Prix prédit : ${prix_predit:.2f}\n")

# Prédictions pour les diamants du TP
print("=== DIAMANTS DU TP ===\n")

print("Diamant 001:")
print("  0.27 carat, Ideal, H, VVS1")
prix_001 = predire_prix(0.27, 'Ideal', 'H', 'VVS1', 59.4, 53, 4, 4.05, 2.39)
print(f"  Prix estimé : ${prix_001:.2f}\n")

print("Diamant 002:")
print("  0.51 carat, Good, D, VVS2")
prix_002 = predire_prix(0.51, 'Good', 'D', 'VVS2', 81.4, 66, 7.6, 4.3, 3.26)
print(f"  Prix estimé : ${prix_002:.2f}")
