import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv("ecommerce_dataset.csv")


# STEP 1: NLP (TEXT FEATURES)

vectorizer = CountVectorizer()
X_text = vectorizer.fit_transform(df["title"].astype(str))


# STEP 2: BASIC RULE FEATURES

df["is_plastic"] = df["title"].str.contains("hoodie|shoes|sneakers|tablet", case=False).astype(int)
df["is_recyclable"] = df["title"].str.contains("steel|metal|vacuum|braun", case=False).astype(int)
df["is_organic"] = df["title"].str.contains("nestle|fruit|organic|food", case=False).astype(int)

# Combine features
import numpy as np
X = np.hstack([
    X_text.toarray(),
    df[["is_plastic", "is_recyclable", "is_organic"]]
])


# TARGET 1: CLASSIFICATION

df["eco_label"] = (
    df["is_recyclable"] * 2 +
    df["is_organic"] * 2 +
    (1 - df["is_plastic"]) * 1
)

df["eco_label"] = df["eco_label"].apply(
    lambda x: "Eco" if x >= 3 else ("Medium" if x == 2 else "Non-Eco")
)

le = LabelEncoder()
y_class = le.fit_transform(df["eco_label"])


# TARGET 2: REGRESSION

y_reg = (
    df["is_recyclable"] * 50 +
    df["is_organic"] * 30 +
    (1 - df["is_plastic"]) * 20
)


# TRAIN MODELS

X_train, X_test, y_train_c, y_test_c = train_test_split(X, y_class, test_size=0.2)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train_c)

reg = LinearRegression()
reg.fit(X, y_reg)


# TEST

print("Classification Sample:", le.inverse_transform(clf.predict(X_test)[:5]))
print("Regression Sample:", reg.predict(X[:5]))
