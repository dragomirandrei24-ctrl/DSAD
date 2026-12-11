#identificati un set de date (potrivit pentru CCA)
#identificati gruparile de variabile din setul de date
#creati un script python pentru a calcula scorurile celor 2 grupari de variabile
#procentele pentru variabile
#reprezentati vizual scorurile


# pune label la matricile pe care ti lea facut ai

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import CCA

# 1. Încărcarea setului de date (descărcat de pe Kaggle: bodyfat.csv)
df = pd.read_csv("bodyfat.csv")

# 2. Definirea celor două grupări de variabile
cols_X = ["Density", "BodyFat", "Age", "Weight", "Height"] #parametri golbali ( aleg ceea ce reprezinta modelul al nivel macro / descriu starea )
cols_Y = ["Neck", "Chest", "Abdomen", "Hip", "Thigh",
          "Knee", "Ankle", "Biceps", "Forearm", "Wrist"] # restul de parametri care raman dupa ce i-am ales pe cei globali

X = df[cols_X]
Y = df[cols_Y]

# 3. Standardizarea variabilelor (medie 0, abatere standard 1)
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
Y_scaled = scaler_Y.fit_transform(Y)

# 4. Aplicarea CCA și calcularea scorurilor canonice (U și V)
n_comp = min(X.shape[1], Y.shape[1])
cca = CCA(n_components=n_comp)
U, V = cca.fit_transform(X_scaled, Y_scaled)

# Salvarea scorurilor în DataFrame-uri
scores_X = pd.DataFrame(U, columns=[f"U{i+1}" for i in range(n_comp)])
scores_Y = pd.DataFrame(V, columns=[f"V{i+1}" for i in range(n_comp)])

print("=== Primele 5 scoruri canonice pentru Gruparea X (U) ===")
print(scores_X.head().round(3))
print("\n=== Primele 5 scoruri canonice pentru Gruparea Y (V) ===")
print(scores_Y.head().round(3))

# Corelațiile canonice (r) și varianța comună (R^2 %) pentru fiecare pereche
canon_corrs = [np.corrcoef(U[:, i], V[:, i])[0, 1] for i in range(n_comp)]
corr_df = pd.DataFrame({
    "Pereche_Canonica": [f"Perechea {i+1}" for i in range(n_comp)],
    "Corelatie_r": np.round(canon_corrs, 4),
    "Varianta_Comuna_%": np.round((np.array(canon_corrs) ** 2) * 100, 2)
})
print("\n=== Corelații canonice și varianță comună ===")
print(corr_df.to_string(index=False))

# 5. Procentele pentru variabile (varianța explicată de fiecare axă canonică)
# Corelația dintre variabilele inițiale și scorurile canonice (loadings), ridicată la pătrat * 100
loadings_X = np.corrcoef(X_scaled.T, U.T)[:len(cols_X), len(cols_X):]
pct_X = pd.DataFrame(
    (loadings_X ** 2) * 100,
    index=cols_X,
    columns=[f"U{i+1} (%)" for i in range(n_comp)]
)

loadings_Y = np.corrcoef(Y_scaled.T, V.T)[:len(cols_Y), len(cols_Y):]
pct_Y = pd.DataFrame(
    (loadings_Y ** 2) * 100,
    index=cols_Y,
    columns=[f"V{i+1} (%)" for i in range(n_comp)]
)

print("\n=== Procentul de varianță explicată pentru variabilele din X (%) ===")
print(pct_X.round(2))
print("\n=== Procentul de varianță explicată pentru variabilele din Y (%) ===")
print(pct_Y.round(2))

# 6. Reprezentarea vizuală a scorurilor canonice (Perechea 1 și Perechea 2)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Grafic 1: Scorurile primei perechi canonice (U1 vs V1)
sns.regplot(x=scores_X["U1"], y=scores_Y["V1"], ax=axes[0],
            scatter_kws={"alpha": 0.6, "color": "#1f77b4"},
            line_kws={"color": "#d62728", "lw": 2})
axes[0].set_title(f"Prima pereche canonică (U1 vs V1) | r = {canon_corrs[0]:.3f}")
axes[0].set_xlabel("Scoruri X (U1 - Compoziție corporală)")
axes[0].set_ylabel("Scoruri Y (V1 - Circumferințe)")

# Grafic 2: Scorurile celei de-a doua perechi canonice (U2 vs V2)
sns.regplot(x=scores_X["U2"], y=scores_Y["V2"], ax=axes[1],
            scatter_kws={"alpha": 0.6, "color": "#2ca02c"},
            line_kws={"color": "#d62728", "lw": 2})
axes[1].set_title(f"A doua pereche canonică (U2 vs V2) | r = {canon_corrs[1]:.3f}")
axes[1].set_xlabel("Scoruri X (U2 - Compoziție corporală)")
axes[1].set_ylabel("Scoruri Y (V2 - Circumferințe)")

plt.tight_layout()
plt.show()