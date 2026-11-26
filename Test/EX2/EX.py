import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pop = pd.read_csv("countries_population.csv")
prod = pd.read_csv("countries_2010_2023.csv")


df = pd.merge(prod, pop[["Country_Number","Continent","Population"]], on="Country_Number")

Cerinta1  = df.copy()
Cerinta1["Productie Medie"] = (Cerinta1[["2010","2011","2012","2013","2014","2015","2016",
"2017","2018","2019","2020","2021","2022","2023"]].sum(axis=1) / 14).round(2)

Cerinta1 = Cerinta1.drop(columns=["2010","2011","2012","2013","2014","2015","2016",
"2017","2018","2019","2020","2021","2022","2023","Continent","Population"])

Cerinta1 = Cerinta1.sort_values(by="Productie Medie", ascending=False)

Cerinta1.to_csv("Cerinta1.csv", index=False)


Cerinta2 = prod.copy()

ani = ["2010", "2011", "2012", "2013", "2014", "2015", "2016",
       "2017", "2018", "2019", "2020", "2021", "2022", "2023"]

Cerinta2 = Cerinta2[Cerinta2[ani].sum(axis=1) > 0]

Cerinta2["Anul"] = Cerinta2[ani].idxmax(axis=1)
Cerinta2 = Cerinta2.drop(columns=ani)
Cerinta2.to_csv("Cerinta2.csv", index=False)

Cerinta3 = df.copy()

Cerinta3 = df.groupby("Continent")[ani + ["Population"]].sum()
Cerinta3.to_csv("Cerinta3.csv", index=False)



