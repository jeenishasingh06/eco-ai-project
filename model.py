import pandas as pd

df = pd.read_csv("ecommerce_dataset.csv")

df["is_plastic"] = 0
df["is_recyclable"] = 0
df["is_organic"] = 0

for i in range(len(df)):
    text = str(df.loc[i, "title"]).lower()

    if "hoodie" in text or "shoes" in text or "sneakers" in text:
        df.loc[i, "is_plastic"] = 1

    if "steel" in text or "metal" in text or "vacuum" in text:
        df.loc[i, "is_recyclable"] = 1

    if "nestle" in text or "fruit" in text or "organic" in text:
        df.loc[i, "is_organic"] = 1

df["eco_score"] = (
    df["is_recyclable"] * 50 +
    df["is_organic"] * 30 +
    (1 - df["is_plastic"]) * 20
)

print(df[["title", "is_plastic", "is_recyclable", "is_organic", "eco_score"]].head(10))
