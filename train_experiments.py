import os
import time
import ssl
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ssl._create_default_https_context = ssl._create_unverified_context

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    make_scorer,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

OUTPUT_DIR = "output_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)
LOCAL_CSV = "data.csv"


# ==============================================================================
# 1. DATA COLLECTION & DECISION POINT AUDIT (END OF SEMESTER 1)
# ==============================================================================
print("=" * 80)
print("STEP 1: DATA COLLECTION & DECISION POINT VERIFICATION")
print("=" * 80)

if os.path.exists(LOCAL_CSV):
    df = pd.read_csv(LOCAL_CSV, sep=";")
    print(f"Loaded dataset from local '{LOCAL_CSV}'.")
else:
    dataset = fetch_ucirepo(id=697)
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    df.to_csv(LOCAL_CSV, sep=";", index=False)
    print(f"Fetched dataset from UCI Repository (ID: 697) and saved to '{LOCAL_CSV}'.")

df.columns = df.columns.str.strip()
df = df.dropna().drop_duplicates()

print(f"Usable Row Count: {df.shape[0]} student records")
print("Class Distribution:")
for label, count in df["Target"].value_counts().items():
    print(f"  - {label}: {count} ({count / len(df) * 100:.2f}%)")

# Generate EDA Figures (Class Distribution & Sem 1 Approved Units Boxplot)
plt.figure(figsize=(8, 5))
order_classes = ["Dropout", "Enrolled", "Graduate"]
palette_colors = ["#d9534f", "#f0ad4e", "#3cb371"]
ax = sns.countplot(data=df, x="Target", order=order_classes, palette=palette_colors)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                ha="center", va="bottom", fontsize=11, xytext=(0, 3), textcoords="offset points")
plt.title(f"Distribution of Student Academic Outcomes (n = {len(df):,})", fontweight="bold")
plt.xlabel("Academic Outcome")
plt.ylabel("Number of Students")
plt.ylim(0, df["Target"].value_counts().max() * 1.12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "1_class_distribution.png"), dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Target", y="Curricular units 1st sem (approved)",
            order=order_classes, palette=palette_colors)
plt.title("1st Semester Approved Curricular Units by Outcome", fontweight="bold")
plt.xlabel("Academic Outcome")
plt.ylabel("Approved Units (1st Semester)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "2_sem1_approved_boxplot.png"), dpi=300)
plt.close()

# Exclude all 2nd semester fields so prediction strictly uses End-of-Semester-1 data
sem2_cols = [col for col in df.columns if "2nd sem" in col.lower()]
df_sem1 = df.drop(columns=sem2_cols)

target_col = "Target"
X = df_sem1.drop(columns=[target_col])
y_raw = df_sem1[target_col]

print(f"\nExcluded 2nd-Semester Fields ({len(sem2_cols)}): {sem2_cols}")
print(f"Eligible End-of-Semester-1 Fields ({X.shape[1]}):")
for i, col in enumerate(X.columns, 1):
    print(f"  {i:02d}. {col}")

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)
class_names = list(label_encoder.classes_)
dropout_idx = class_names.index("Dropout")
enrolled_idx = class_names.index("Enrolled")
graduate_idx = class_names.index("Graduate")


# ==============================================================================
# 2. STRATIFIED 80/20 SPLIT (TEST SET KEPT UNTOUCHED UNTIL FINAL EVALUATION)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\n" + "=" * 80)
print("STEP 2: DATA SPLITTING")
print("=" * 80)
print(f"Training Set (for Stratified 5-Fold CV & Tuning): {len(X_train)} records (80%)")
print(f"Untouched Test Set (for Single Final Evaluation): {len(X_test)} records (20%)")


# ==============================================================================
# 3. STRATIFIED 5-FOLD CROSS-VALIDATION & TUNING WITHIN TRAINING SET
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 3: STRATIFIED 5-FOLD CROSS-VALIDATION (TRAINING SET ONLY)")
print("=" * 80)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def dropout_precision_func(y_true, y_pred):
    return precision_score(y_true, y_pred, labels=[dropout_idx], average="macro", zero_division=0)

def dropout_recall_func(y_true, y_pred):
    return recall_score(y_true, y_pred, labels=[dropout_idx], average="macro", zero_division=0)

scoring = {
    "accuracy": "accuracy",
    "macro_precision": make_scorer(precision_score, average="macro", zero_division=0),
    "macro_recall": make_scorer(recall_score, average="macro", zero_division=0),
    "macro_f1": "f1_macro",
    "dropout_precision": make_scorer(dropout_precision_func),
    "dropout_recall": make_scorer(dropout_recall_func),
}

baseline_candidates = {
    "Majority-Class Baseline": DummyClassifier(strategy="most_frequent"),
    "Decision Tree (Baseline)": DecisionTreeClassifier(random_state=42),
    "Random Forest (Baseline)": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Logistic Regression (Baseline)": Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, random_state=42))
    ])
}

tuned_grids = {
    "Decision Tree (CV-Tuned + Balanced)": (
        DecisionTreeClassifier(class_weight="balanced", random_state=42),
        {"max_depth": [6, 8, 10, 12], "min_samples_split": [5, 10, 20]}
    ),
    "Random Forest (CV-Tuned + Balanced)": (
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
        {"n_estimators": [200, 300], "max_depth": [12, 14, 16], "min_samples_leaf": [2, 3, 5]}
    ),
    "Logistic Regression (CV-Tuned + Balanced)": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
        ]),
        {"lr__C": [0.1, 0.5, 1.0, 2.0]}
    )
}

cv_results_list = []
fitted_pipelines = {}

# Evaluate Baselines with 5-Fold Stratified CV
for name, model in baseline_candidates.items():
    start_t = time.time()
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    elapsed = time.time() - start_t

    model.fit(X_train, y_train)
    fitted_pipelines[name] = model

    cv_results_list.append({
        "Model Configuration": name,
        "CV Accuracy": round(scores["test_accuracy"].mean(), 4),
        "CV Macro F1": round(scores["test_macro_f1"].mean(), 4),
        "CV F1 Std": round(scores["test_macro_f1"].std(), 4),
        "CV Dropout Precision": round(scores["test_dropout_precision"].mean(), 4),
        "CV Dropout Recall": round(scores["test_dropout_recall"].mean(), 4),
        "CV Time (s)": round(elapsed, 3)
    })

# Tune and Evaluate Proposed Models with GridSearchCV (5-Fold Stratified CV)
for name, (estimator, param_grid) in tuned_grids.items():
    start_t = time.time()
    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True
    )
    grid.fit(X_train, y_train)
    elapsed = time.time() - start_t

    best_est = grid.best_estimator_
    scores = cross_validate(best_est, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    fitted_pipelines[name] = best_est

    print(f"Best Params for {name}: {grid.best_params_}")

    cv_results_list.append({
        "Model Configuration": name,
        "CV Accuracy": round(scores["test_accuracy"].mean(), 4),
        "CV Macro F1": round(scores["test_macro_f1"].mean(), 4),
        "CV F1 Std": round(scores["test_macro_f1"].std(), 4),
        "CV Dropout Precision": round(scores["test_dropout_precision"].mean(), 4),
        "CV Dropout Recall": round(scores["test_dropout_recall"].mean(), 4),
        "CV Time (s)": round(elapsed, 3)
    })

cv_df = pd.DataFrame(cv_results_list).sort_values(by="CV Macro F1", ascending=False)
print("\n--- Stratified 5-Fold Cross-Validation Summary (Training Set) ---")
print(cv_df.to_string(index=False))
cv_df.to_csv(os.path.join(OUTPUT_DIR, "cv_results.csv"), index=False)

chosen_model_name = cv_df.iloc[0]["Model Configuration"]
chosen_model = fitted_pipelines[chosen_model_name]
majority_model = fitted_pipelines["Majority-Class Baseline"]

print(f"\nSelected Model from CV (Highest CV Macro F1): {chosen_model_name}")


# ==============================================================================
# 4. SINGLE FINAL EVALUATION ON UNTOUCHED TEST SET
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 4: FINAL EVALUATION ON UNTOUCHED TEST SET (n = 885)")
print("=" * 80)

final_eval_rows = []
for name, model in [("Majority-Class Baseline", majority_model), (chosen_model_name, chosen_model)]:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_p = precision_score(y_test, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_test, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    drop_p = precision_score(y_test, y_pred, labels=[dropout_idx], average="macro", zero_division=0)
    drop_r = recall_score(y_test, y_pred, labels=[dropout_idx], average="macro", zero_division=0)

    final_eval_rows.append({
        "Model": name,
        "Test Accuracy": round(acc, 4),
        "Test Macro Precision": round(macro_p, 4),
        "Test Macro Recall": round(macro_r, 4),
        "Test Macro F1": round(macro_f1, 4),
        "Dropout Precision": round(drop_p, 4),
        "Dropout Recall": round(drop_r, 4)
    })

final_test_df = pd.DataFrame(final_eval_rows)
print(final_test_df.to_string(index=False))
final_test_df.to_csv(os.path.join(OUTPUT_DIR, "final_test_results.csv"), index=False)

y_pred_best = chosen_model.predict(X_test)
print(f"\n--- Detailed Test Classification Report: {chosen_model_name} ---")
print(classification_report(y_test, y_pred_best, target_names=class_names, digits=4))


# ==============================================================================
# 5. CONFUSION MATRIX, FEATURE IMPORTANCE & ERROR ANALYSIS
# ==============================================================================
print("=" * 80)
print("STEP 5: CONFUSION MATRIX & ERROR ANALYSIS (UNTOUCHED TEST SET)")
print("=" * 80)

cm = confusion_matrix(y_test, y_pred_best)
total_dropouts = cm[dropout_idx].sum()
correct_dropouts = cm[dropout_idx, dropout_idx]
missed_dropout_as_enrolled = cm[dropout_idx, enrolled_idx]
missed_dropout_as_grad = cm[dropout_idx, graduate_idx]
false_dropout_from_enrolled = cm[enrolled_idx, dropout_idx]
false_dropout_from_grad = cm[graduate_idx, dropout_idx]
total_enrolled = cm[enrolled_idx].sum()
correct_enrolled = cm[enrolled_idx, enrolled_idx]

print(f"Actual Dropouts in Test Set: {total_dropouts}")
print(f"  - Correctly flagged as Dropout: {correct_dropouts} ({correct_dropouts / total_dropouts * 100:.2f}%)")
print(f"  - Missed (predicted as Enrolled): {missed_dropout_as_enrolled}")
print(f"  - Missed (predicted as Graduate): {missed_dropout_as_grad}")
print(f"False Dropout Alerts (False Positives): {false_dropout_from_enrolled + false_dropout_from_grad}")
print(f"  - Actually Enrolled: {false_dropout_from_enrolled}")
print(f"  - Actually Graduate: {false_dropout_from_grad}")
print(f"Minority 'Enrolled' Class Correctly Identified: {correct_enrolled} / {total_enrolled} ({correct_enrolled / total_enrolled * 100:.2f}%)")

# Save Confusion Matrix Figure
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap="Blues")
plt.title(f"Untouched Test Set Confusion Matrix\n{chosen_model_name}", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "best_model_cm.png"), dpi=300)
plt.close()

# Save CV Comparison Chart
plt.figure(figsize=(10, 5))
sns.barplot(data=cv_df, x="CV Macro F1", y="Model Configuration", palette="viridis")
plt.title("Stratified 5-Fold CV Comparison (Training Set Macro F1-Score)", fontweight="bold")
plt.xlim(0, 1.0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "cv_model_comparison.png"), dpi=300)
plt.close()

# Save Top 10 Feature Importance Chart (for Random Forest)
rf_model = fitted_pipelines["Random Forest (CV-Tuned + Balanced)"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(9, 5))
sns.barplot(x=importances.values, y=importances.index, palette="mako")
plt.title("Top 10 Most Important Features (Tuned Random Forest)", fontweight="bold")
plt.xlabel("Feature Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "5_feature_importance.png"), dpi=300)
plt.close()


# ==============================================================================
# 6. ABLATION STUDY (5-FOLD CV ON TRAINING SET TO PREVENT TEST LEAKAGE)
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 6: ABLATION STUDY (5-FOLD CV WITHIN TRAINING SET)")
print("=" * 80)

academic_cols = [
    c for c in X.columns
    if "1st sem" in c.lower() or "admission" in c.lower() or "previous qualification" in c.lower()
]

ablation_scores_full = cross_validate(chosen_model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
ablation_scores_acad = cross_validate(chosen_model, X_train[academic_cols], y_train, cv=cv, scoring=scoring, n_jobs=-1)

ablation_df = pd.DataFrame([
    {
        "Feature Set": f"Full Sem 1 + Socio-Economic ({X.shape[1]} features)",
        "CV Accuracy": round(ablation_scores_full["test_accuracy"].mean(), 4),
        "CV Macro F1": round(ablation_scores_full["test_macro_f1"].mean(), 4),
        "CV Dropout Precision": round(ablation_scores_full["test_dropout_precision"].mean(), 4),
        "CV Dropout Recall": round(ablation_scores_full["test_dropout_recall"].mean(), 4)
    },
    {
        "Feature Set": f"Academic Features Only ({len(academic_cols)} features)",
        "CV Accuracy": round(ablation_scores_acad["test_accuracy"].mean(), 4),
        "CV Macro F1": round(ablation_scores_acad["test_macro_f1"].mean(), 4),
        "CV Dropout Precision": round(ablation_scores_acad["test_dropout_precision"].mean(), 4),
        "CV Dropout Recall": round(ablation_scores_acad["test_dropout_recall"].mean(), 4)
    }
])

print(ablation_df.to_string(index=False))
ablation_df.to_csv(os.path.join(OUTPUT_DIR, "ablation_results.csv"), index=False)


# ==============================================================================
# 7. SAVE CHOSEN MODEL ARTIFACT FOR STREAMLIT PROTOTYPE
# ==============================================================================
artifact = {
    "model": chosen_model,
    "model_name": chosen_model_name,
    "feature_names": list(X.columns),
    "class_names": class_names,
    "default_values": X.median().to_dict()
}
joblib.dump(artifact, "best_model.pkl")
print(f"\nSaved chosen model ('{chosen_model_name}') to 'best_model.pkl' for app.py.")