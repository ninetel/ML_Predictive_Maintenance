import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Load data
df = pd.read_csv("ai4i2020.csv")

print(df.head())
df.drop(["UDI", "Product ID"], axis=1, inplace=True)

df["Type"] = LabelEncoder().fit_transform(df["Type"])

y = df["Machine failure"]
X = df.drop(["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"], axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train.columns = [str(col).replace("[", "").replace("]", "").replace("<", "") for col in X_train.columns]
X_test.columns = [str(col).replace("[", "").replace("]", "").replace("<", "") for col in X_test.columns]


# Random Forest
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
print("Random Forest Results:")
print(classification_report(y_test, rf_preds))


# XGBoost (with basic tuning)
xgb = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42
)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)
print("XGBoost Results:")
print(classification_report(y_test, xgb_preds))


# Visualisation of Feature Importance from XGBoost
importances = xgb.feature_importances_
features = X.columns

plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=features)
plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.savefig("plots/xgb_feature_importance.png")
plt.close()


os.makedirs("models", exist_ok=True)
joblib.dump(xgb, "models/xgb_model.pkl")


