import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load dataset
df = pd.read_csv("data/customer_data.csv")

print(df.head())
print(df.info())
print(df.describe())

# Check missing values
print(df.isnull().sum())

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Missing after conversion:", df["TotalCharges"].isnull().sum())

df.dropna(inplace=True)
print("Shape after cleaning:", df.shape)

# Churn distribution
churn_rate = df["Churn"].value_counts(normalize=True) * 100
print(churn_rate)

sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Churn by Contract Type")
plt.show()


# ======================
# MODEL EXPERIMENTATION
# ======================

df = df.drop("customerID", axis=1)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

X = df.drop("Churn", axis=1)
y = df["Churn"]

X = pd.get_dummies(X, drop_first=True)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

log_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=5000,
        solver="liblinear",
        class_weight="balanced"
    ))
])

log_pipeline.fit(X_train, y_train)

y_pred = log_pipeline.predict(X_test)
y_prob = log_pipeline.predict_proba(X_test)[:,1]

print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))