import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report

df = pd.read_csv("data/responses.csv").dropna(subset=["Punctuality"])
y = df["Punctuality"].str.contains("late").astype(int)   # 1 = often running late
X = df.drop(columns="Punctuality")
print("Rows and features:", X.shape, "| missing values:", X.isna().sum().sum())
print("Share often late:", round(y.mean(), 3))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)])

models = {
    "Logistic Regression": (LogisticRegression(max_iter=5000, class_weight="balanced"),
                            {"model__C": [0.001, 0.01, 0.1, 1]}),
    "Random Forest": (RandomForestClassifier(random_state=42, class_weight="balanced"),
                      {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [1, 5]}),
    "SVM": (SVC(class_weight="balanced"), {"model__C": [0.1, 1, 10]}),
}
scores = {}
for name, (model, grid) in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    scores[name] = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
    print(f"{name}: CV ROC AUC = {scores[name]:.3f}")

best = max(scores, key=scores.get)
model, grid = models[best]
search = GridSearchCV(Pipeline([("prep", prep), ("model", model)]), grid, cv=5,
                      scoring="roc_auc", return_train_score=True)
search.fit(X_train, y_train)
print("\nBest model:", best, search.best_params_)
print(pd.DataFrame(search.cv_results_)[["params", "mean_train_score", "mean_test_score"]].to_string())
print(classification_report(y_test, search.predict(X_test), zero_division=0))

with open("model.pkl", "wb") as f:
    pickle.dump(search.best_estimator_, f)
with open("model.pkl", "rb") as f:
    pickle.load(f).predict(X_test)
X_test.head(10).to_csv("sample_students.csv", index=False)
print("DONE: model.pkl and sample_students.csv are saved")