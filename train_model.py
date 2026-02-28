import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

df = pd.read_csv("creditcard.csv")

X = df.drop("Class", axis=1)   # Time, V1..V28, Amount
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=3000)
model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")
print("✅ Trained on creditcard.csv and saved model.pkl")
print("✅ Features used:", list(X.columns))