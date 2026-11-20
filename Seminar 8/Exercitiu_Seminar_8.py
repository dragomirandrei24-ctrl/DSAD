import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix

date = pd.read_csv("hernia.csv")
predictori = date.iloc[:, :-1]
clasa = date.iloc[:, -1]

clasa.value_counts().reset_index().to_csv("clase_count.csv", index=False)

medii_predictori = date.groupby(clasa.name).mean()
medii_predictori.to_csv("medii_predictori_pe_clasa.csv")

plt.figure(figsize=(8, 5))
sns.boxplot(data=date, x=clasa.name, y="degree_spondylolisthesis")
plt.title("Distribuția degree_spondylolisthesis pe clase")
plt.show()

X_antrenare, X_test, y_antrenare, y_test = train_test_split(
    predictori, clasa, test_size=0.3, stratify=clasa, random_state=42
)

model_lda = LinearDiscriminantAnalysis()
model_lda.fit(X_antrenare, y_antrenare)
print("classes_:", model_lda.classes_)
print("priors_:", model_lda.priors_)

predictii_test = model_lda.predict(X_test)
pd.DataFrame({"clasa_reala": y_test, "clasa_prezisa": predictii_test}).to_csv(
    "Predictii_test.csv", index=False
)

acuratete = accuracy_score(y_test, predictii_test)
pd.DataFrame({"acuratete": [acuratete]}).to_csv("Acuratete_lda.csv", index=False)

matrice_confuzie = confusion_matrix(y_test, predictii_test, labels=model_lda.classes_)
pd.DataFrame(
    matrice_confuzie, index=model_lda.classes_, columns=model_lda.classes_
).to_csv("CM_lda.csv")

z = model_lda.transform(X_antrenare)
tabel_z = pd.DataFrame(z, columns=["Z1", "Z2"])
tabel_z.to_csv("z.csv", index=False)

tabel_z["clasa"] = y_antrenare.values
centre = tabel_z.groupby("clasa")[["Z1", "Z2"]].mean()

plt.figure(figsize=(8, 6))
sns.scatterplot(data=tabel_z, x="Z1", y="Z2", hue="clasa")
plt.scatter(centre["Z1"], centre["Z2"], color="black", marker="X", s=150, label="Centre")
plt.title("Proiecția LDA (Z1 vs Z2)")
plt.legend()
plt.show()


def f_distributii(set_date, lista_predictori, nume_clasa):
    n = len(lista_predictori)
    randuri = int(np.ceil(n / 3))
    fig, axe = plt.subplots(randuri, 3, figsize=(15, 4 * randuri))
    axe = axe.flatten()

    for i, col in enumerate(lista_predictori):
        sns.kdeplot(data=set_date, x=col, hue=nume_clasa, fill=True, common_norm=False, ax=axe[i])
        axe[i].set_title(col)

    for j in range(n, len(axe)):
        fig.delaxes(axe[j])

    plt.tight_layout()
    plt.show()

f_distributii(date, predictori.columns, clasa.name)