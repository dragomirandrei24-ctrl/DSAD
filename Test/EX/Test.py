import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

# ==========================================
# 1. Citirea și prelucrarea datelor
# ==========================================
i2014 = pd.read_csv("I2014.csv")
pop = pd.read_csv("PopulatieLocalitati.csv")

# Cerința 1: Raport CA / NrSal (descrescător)
out1 = i2014[i2014["NrSal"] > 0].copy()
out1["Raport CA/NrSal"] = (out1["TotalCifraAfaceri"] / out1["NrSal"]).round(3)
out1 = out1[["Siruta", "DenLocalitate", "Raport CA/NrSal"]].sort_values(
    by="Raport CA/NrSal", ascending=False
)
out1.to_csv("Output1.csv", index=False)

# Îmbinarea tabelelor pe codul Siruta
df = pd.merge(
    i2014,
    pop[["Siruta", "Judet", "Populatie"]],
    on="Siruta",
    how="inner",
)

# Cerința 2: Rata ocupării (salariați la 1000 locuitori) pe județ
grup_judet = df.groupby("Judet")[["NrSal", "Populatie"]].sum()
grup_judet["Rata Ocuparii"] = (grup_judet["NrSal"] / grup_judet["Populatie"]) * 1000
out2 = (
    grup_judet[["Rata Ocuparii"]]
    .sort_values(by="Rata Ocuparii", ascending=False)
    .reset_index()
)
out2.to_csv("Output2.csv", index=False)

# Cerința 3: Localitatea cu cel mai mare profit pe locuitor din fiecare județ
df_profit = df[df["Populatie"] > 0].copy()
df_profit["ProfitPeLocuitor"] = df_profit["TotalProfit"] / df_profit["Populatie"]
idx_max = df_profit.groupby("Judet")["ProfitPeLocuitor"].idxmax()
out3 = (
    df_profit.loc[idx_max, ["Judet", "DenLocalitate"]]
    .rename(columns={"DenLocalitate": "Localitate"})
    .sort_values(by="Judet")
)
out3.to_csv("Output3.csv", index=False)

# Cerința 4: Media ponderată a celor 5 indicatori pe județ (pondere = Populatie)
indicatori = [
    "NrFirme",
    "NrSal",
    "TotalCifraAfaceri",
    "TotalProfit",
    "TotalPierdere",
]

ponderate = df[indicatori].multiply(df["Populatie"], axis=0)
ponderate["Judet"] = df["Judet"]

out4 = (
    ponderate.groupby("Judet")[indicatori]
    .sum()
    .div(df.groupby("Judet")["Populatie"].sum(), axis=0)
    .round(3)
    .reset_index()
)
out4.to_csv("Output4.csv", index=False)

# ==========================================
# 2. Diagrame
# ==========================================

# Diagrama 1: Bar chart — Top 10 județe după rata ocupării
top10_judete = out2.head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=top10_judete, x="Rata Ocuparii", y="Judet", color="steelblue")
plt.title("Top 10 județe după rata ocupării (salariați la 1000 locuitori)")
plt.xlabel("Salariați / 1000 locuitori")
plt.ylabel("Județ")
plt.tight_layout()
plt.show()

# Diagrama 2: Heatmap — Matricea de corelație a indicatorilor
coloane_num = [
    "Populatie",
    "NrFirme",
    "NrSal",
    "TotalCifraAfaceri",
    "TotalProfit",
    "TotalPierdere",
]
corelatii = df[coloane_num].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corelatii, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Matricea de corelație a indicatorilor economici")
plt.tight_layout()
plt.show()

# Diagrama 3: Scatter plot — Populație vs. Cifră de afaceri (scară logaritmică)
date_valide = df[(df["Populatie"] > 0) & (df["TotalCifraAfaceri"] > 0)]

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=date_valide,
    x="Populatie",
    y="TotalCifraAfaceri",
    alpha=0.6,
)
plt.xscale("log")
plt.yscale("log")
plt.title("Relația dintre Populație și Cifra de Afaceri (scară logaritmică)")
plt.xlabel("Populație (log)")
plt.ylabel("Total Cifră de Afaceri (log)")
plt.tight_layout()
plt.show()

# Diagrama 4: Histogramă + KDE — Distribuția ratei ocupării pe județe
plt.figure(figsize=(9, 5))
sns.histplot(data=out2, x="Rata Ocuparii", bins=12, kde=True, color="teal")
plt.title("Distribuția ratei ocupării la nivel de județ")
plt.xlabel("Rata ocupării (salariați / 1000 locuitori)")
plt.ylabel("Număr de județe")
plt.tight_layout()
plt.show()

# Diagrama 5: Bare grupate — Profit total vs. Pierdere totală (Top 8 județe)
top8 = (
    df.groupby("Judet")[["TotalCifraAfaceri", "TotalProfit", "TotalPierdere"]]
    .sum()
    .sort_values("TotalCifraAfaceri", ascending=False)
    .head(8)
)

top8[["TotalProfit", "TotalPierdere"]].plot(kind="bar", figsize=(10, 6))
plt.title("Profit total vs. Pierdere totală — Top 8 județe")
plt.xlabel("Județ")
plt.ylabel("Valoare (RON)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()