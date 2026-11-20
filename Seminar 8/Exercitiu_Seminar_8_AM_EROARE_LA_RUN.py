import csv
import math
from collections import Counter, defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")  # Evită conflictele DLL ale ferestrelor grafice Windows/PyCharm
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Încărcarea fișierului hernia.csv și separarea predictorilor de variabila clasă
with open("hernia.csv", mode="r", encoding="utf-8", newline="") as fisier:
    cititor = csv.reader(fisier)
    antet = [col.strip() for col in next(cititor)]
    randuri = [rand for rand in cititor if rand]

antet_mic = [col.lower() for col in antet]
index_clasa = antet_mic.index("class") if "class" in antet_mic else len(antet) - 1
nume_col_clasa = antet[index_clasa]
nume_predictori = [col for i, col in enumerate(antet) if i != index_clasa]

predictori = []
clasa = []
for rand in randuri:
    clasa.append(rand[index_clasa].strip())
    predictori.append([float(val) for i, val in enumerate(rand) if i != index_clasa])

# 2. Numărul de instanțe pe fiecare clasă -> clase_count.csv
numar_clase = Counter(clasa)
with open("clase_count.csv", mode="w", encoding="utf-8", newline="") as fisier:
    scriitor = csv.writer(fisier)
    scriitor.writerow(["clasa", "numar_instante"])
    for nume_clasa, aparitii in numar_clase.items():
        scriitor.writerow([nume_clasa, aparitii])

# 3. Mediile predictorilor grupate pe clasă -> medii_predictori_pe_clasa.csv
valori_pe_clasa = defaultdict(list)
for x_rand, y_val in zip(predictori, clasa):
    valori_pe_clasa[y_val].append(x_rand)

with open("medii_predictori_pe_clasa.csv", mode="w", encoding="utf-8", newline="") as fisier:
    scriitor = csv.writer(fisier)
    scriitor.writerow([nume_col_clasa] + nume_predictori)
    for nume_clasa, lista_randuri in valori_pe_clasa.items():
        medii = [mean(coloana) for coloana in zip(*lista_randuri)]
        scriitor.writerow([nume_clasa] + medii)

# 4. Un grafic pentru un predictor (ex. degree_spondylolisthesis) pe clase
predictor_ales = (
    "degree_spondylolisthesis"
    if "degree_spondylolisthesis" in nume_predictori
    else nume_predictori[-1]
)
idx_predictor_ales = nume_predictori.index(predictor_ales)
clase_ordonate = sorted(numar_clase.keys())

date_boxplot = [
    [x[idx_predictor_ales] for x, y in zip(predictori, clasa) if y == c]
    for c in clase_ordonate
]

plt.figure(figsize=(8, 5))
plt.boxplot(date_boxplot)
plt.xticks(range(1, len(clase_ordonate) + 1), clase_ordonate)
plt.title(f"Distribuția variabilei {predictor_ales} pe clase")
plt.xlabel("Clasă")
plt.ylabel(predictor_ales)
plt.tight_layout()
plt.savefig("grafic_predictor.png", dpi=150)
plt.close()

# 5. Împărțirea setului de date în antrenare (70%) și testare (30%) cu stratificare
X_antrenare, X_test, y_antrenare, y_test = train_test_split(
    predictori,
    clasa,
    test_size=0.3,
    stratify=clasa,
    random_state=42
)

# 6. Antrenarea modelului LinearDiscriminantAnalysis și afișarea classes_ și priors_
model_lda = LinearDiscriminantAnalysis()
model_lda.fit(X_antrenare, y_antrenare)

print("Clasele identificate (classes_):", model_lda.classes_)
print("Probabilitățile a priori (priors_):", model_lda.priors_)

# 7. Predicția pe setul de testare -> Predictii_test.csv
predictii_test = model_lda.predict(X_test)
with open("Predictii_test.csv", mode="w", encoding="utf-8", newline="") as fisier:
    scriitor = csv.writer(fisier)
    scriitor.writerow(["clasa_reala", "clasa_prezisa"])
    for real, prezis in zip(y_test, predictii_test):
        scriitor.writerow([real, prezis])

# 8. Calculul acurateței și al matricei de confuzie -> Acuratete_lda.csv, CM_lda.csv
acuratete = accuracy_score(y_test, predictii_test)
with open("Acuratete_lda.csv", mode="w", encoding="utf-8", newline="") as fisier:
    scriitor = csv.writer(fisier)
    scriitor.writerow(["acuratete"])
    scriitor.writerow([acuratete])

etichete_clase = list(model_lda.classes_)
matrice_confuzie = confusion_matrix(y_test, predictii_test, labels=etichete_clase)
with open("CM_lda.csv", mode="w", encoding="utf-8", newline="") as fisier:
    scriitor = csv.writer(fisier)
    scriitor.writerow([""] + [f"Prezis_{eticheta}" for eticheta in etichete_clase])
    for eticheta, rand_mc in zip(etichete_clase, matrice_confuzie):
        scriitor.writerow([f"Real_{eticheta}"] + list(rand_mc))

# 9. Proiecția datelor de antrenare în spațiul discriminant -> z.csv (Z1, Z2)
coordonate_z = model_lda.transform(X_antrenare)
coloane_z = [f"Z{i + 1}" for i in range(len(coordonate_z[0]))]

with open("z.csv", mode="w", encoding="utf-8", newline="") as fisier:
    scriitor = csv.writer(fisier)
    scriitor.writerow(coloane_z)
    for rand_z in coordonate_z:
        scriitor.writerow(list(rand_z))

# 10. Grafic scatter Z1 vs Z2 colorat pe clase + centrele grupurilor
plt.figure(figsize=(9, 6))
culori = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

for idx, nume_clasa in enumerate(etichete_clase):
    puncte_clasa = [z for z, y in zip(coordonate_z, y_antrenare) if y == nume_clasa]
    valori_z1 = [p[0] for p in puncte_clasa]
    valori_z2 = [p[1] for p in puncte_clasa]
    culoare = culori[idx % len(culori)]

    plt.scatter(valori_z1, valori_z2, label=nume_clasa, color=culoare, alpha=0.75, s=55)

    centru_z1 = mean(valori_z1)
    centru_z2 = mean(valori_z2)
    plt.scatter(
        [centru_z1],
        [centru_z2],
        color="black",
        marker="X",
        s=200,
        label="Centre de grup" if idx == 0 else ""
    )
    plt.annotate(
        f"Centru {nume_clasa}",
        (centru_z1, centru_z2),
        textcoords="offset points",
        xytext=(6, 6),
        fontweight="bold"
    )

plt.title("Proiecția LDA pe setul de antrenare (Z1 vs Z2) și centrele claselor")
plt.xlabel("Axa discriminantă Z1")
plt.ylabel("Axa discriminantă Z2")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("grafic_lda_z1_z2.png", dpi=150)
plt.close()

# 11. Distribuțiile tuturor predictorilor pe clase (stil f_distributii)
def afiseaza_distributii(lista_x, lista_y, nume_col, clase_lista):
    numar_predictori = len(nume_col)
    numar_coloane = 3
    numar_randuri = math.ceil(numar_predictori / numar_coloane)

    figura, axe = plt.subplots(numar_randuri, numar_coloane, figsize=(15, 4 * numar_randuri))
    axe_lista = list(axe.flat) if hasattr(axe, "flat") else [axe]

    for idx, nume_predictor in enumerate(nume_col):
        axa_curenta = axe_lista[idx]
        for c_idx, nume_clasa in enumerate(clase_lista):
            valori = [x[idx] for x, y in zip(lista_x, lista_y) if y == nume_clasa]
            axa_curenta.hist(
                valori,
                bins=15,
                density=True,
                alpha=0.45,
                label=nume_clasa,
                color=culori[c_idx % len(culori)]
            )
        axa_curenta.set_title(f"Distribuția: {nume_predictor}")
        axa_curenta.set_xlabel(nume_predictor)
        axa_curenta.set_ylabel("Densitate")
        axa_curenta.legend()

    for idx_ramas in range(numar_predictori, len(axe_lista)):
        figura.delaxes(axe_lista[idx_ramas])

    plt.tight_layout()
    plt.savefig("distributii_predictori.png", dpi=150)
    plt.close()

afiseaza_distributii(predictori, clasa, nume_predictori, etichete_clase)
print("Gata! Fișierele CSV și imaginile PNG au fost generate în folderul proiectului.")