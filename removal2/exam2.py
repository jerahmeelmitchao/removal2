import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTENC
from collections import Counter
import matplotlib.pyplot as plt


# ==========================
# LOAD DATA
# ==========================
df = pd.read_excel("C:/removal2/Clean_data.xlsx")

print("\nMissing values BEFORE filling:\n")
print(df.isnull().sum())


# ==========================
# SET TARGET COLUMN
# ==========================
target_col = "Promotion_Status"


# ==========================
# ENCODE TARGET (categorical)
# ==========================
le_target = LabelEncoder()
df[target_col] = le_target.fit_transform(df[target_col])

print("\nEncoded Target Classes:")
print(dict(zip(le_target.classes_, le_target.transform(le_target.classes_))))


# ==========================
# CHECK CLASS DISTRIBUTION
# ==========================
counts = df[target_col].value_counts()

print("\nClass Counts:\n", counts)
print("\nClass Percentage (%):\n", (counts/len(df)*100).round(2))

plt.figure()
plt.bar(counts.index, counts.values)
plt.xlabel("Class")
plt.ylabel("Frequency")
plt.title("Promotion_Status Class Distribution")
plt.show()


# ==========================
# SPLIT BEFORE SMOTE
# ==========================
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)


# ==========================
# CHECK BALANCE STATUS
# ==========================
imbalance_ratio = y_train.value_counts().min() / y_train.value_counts().max()

print(f"\nImbalance Ratio: {imbalance_ratio:.2f}")

# Identify categorical + numeric predictors
cat_cols = X_train.select_dtypes(include=["object"]).columns
num_cols = X_train.select_dtypes(include=[np.number]).columns

print("\nCategorical Predictors:", list(cat_cols))
print("Numeric Predictors:", list(num_cols))


# ==========================
# LABEL-ENCODE CATEGORICAL PREDICTORS
# (required for SMOTENC)
# ==========================
encoders = {}

for c in cat_cols:
    le_col = LabelEncoder()
    X_train[c] = le_col.fit_transform(X_train[c].astype(str))
    X_test[c]  = le_col.transform(X_test[c].astype(str))
    encoders[c] = le_col


# Identify categorical feature index positions
categorical_idx = [X_train.columns.get_loc(c) for c in cat_cols]


# ==========================
# APPLY SMOTENC IF UNBALANCED
# ==========================
if imbalance_ratio >= 0.80:
    print("\nDataset is BALANCED — SMOTE not applied.")
    X_smote, y_smote = X_train, y_train

else:
    print("\nDataset is UNBALANCED — applying SMOTENC...")

    smote = SMOTENC(
        categorical_features=categorical_idx,
        random_state=42
    )

    X_smote, y_smote = smote.fit_resample(X_train, y_train)

    print("\nClass Distribution AFTER SMOTENC:")
    print(Counter(y_smote))

    after_counts = pd.Series(Counter(y_smote))

    plt.figure()
    plt.bar(after_counts.index, after_counts.values)
    plt.xlabel("Class")
    plt.ylabel("Frequency")
    plt.title("Promotion_Status After SMOTENC")
    plt.show()


print("\nSMOTE / NON-SMOTE DATA READY FOR FEATURE SELECTION & MODELING")

#########################################################################################

y_train_labels = le_target.inverse_transform(y_train)
y_test_labels  = le_target.inverse_transform(y_test)

# Only if SMOTE was applied
try:
    y_smote_labels = le_target.inverse_transform(y_smote)
except:
    pass

df_train_labeled = X_train.copy()
df_train_labeled["Promotion_Status"] = y_train_labels

df_test_labeled = X_test.copy()
df_test_labeled["Promotion_Status"] = y_test_labels

print("\nPromotion_Status Class Mapping:")
for label, code in zip(le_target.classes_, le_target.transform(le_target.classes_)):
    print(f"{code} = {label}")

from sklearn.feature_selection import f_classif

print("\n==============================")
print(" ANOVA FEATURE SELECTION")
print("==============================\n")

# ------------------------------------
# Use SMOTE dataset if available
# else fall back to original train set
# ------------------------------------
try:
    X_feats = X_smote
    y_feats = y_smote
    print("Using SMOTENC-balanced dataset for ANOVA.")
except:
    X_feats = X_train
    y_feats = y_train
    print("SMOTE not applied — using training dataset.")


# ------------------------------------
# Ensure target is numeric (required)
# ------------------------------------
if y_feats.dtype == "object":
    print("Target was text — converting back to numeric for ANOVA...")
    y_feats_num = le_target.transform(y_feats)
else:
    y_feats_num = y_feats


# ------------------------------------
# Keep ONLY numeric predictors
# ------------------------------------
numeric_predictors = X_feats.select_dtypes(include=[np.number]).columns
X_numeric = X_feats[numeric_predictors]

print("\nNumeric predictors included in ANOVA:\n")
print(list(numeric_predictors))


# ------------------------------------
# Run ANOVA F-test
# ------------------------------------
f_scores, p_values = f_classif(X_numeric, y_feats_num)

anova_df = pd.DataFrame({
    "Feature": numeric_predictors,
    "F_Score": f_scores,
    "p_value": p_values
}).sort_values(by="F_Score", ascending=False)

print("\nANOVA Results (sorted by F-Score):\n")
print(anova_df)


# ------------------------------------
# Identify statistically significant features
# α = 0.05
# ------------------------------------
# ------------------------------------
# Identify statistically significant features (α = 0.05)
# ------------------------------------
significant = anova_df[anova_df["p_value"] < 0.05]

print("\nSignificant Predictors (p < 0.05):\n")
print(significant[["Feature", "F_Score", "p_value"]])

# Minimum predictors to keep
MIN_FEATURES = 5

if len(significant) >= MIN_FEATURES:
    # Enough significant predictors
    selected_features = significant["Feature"].tolist()
    print(f"\nUsing {len(selected_features)} statistically significant predictors.")

else:
    # Not enough significant predictors → take top-N by F-score
    print(f"\nOnly {len(significant)} significant predictors found.")
    print(f"Forcing top {MIN_FEATURES} predictors based on F-Score instead.")

    selected_features = anova_df["Feature"].head(MIN_FEATURES).tolist()

print("\nFINAL SELECTED PREDICTORS FOR MODELING:\n")
for f in selected_features:
    print("•", f)


################################################################################################

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


print("\n==============================")
print(" STEP 6 — MODEL TRAINING")
print("==============================\n")


# ------------------------------------------
# Choose dataset for training
# Prefer SMOTE-balanced set if it exists
# ------------------------------------------
try:
    X_train_model = X_smote[selected_features]
    y_train_model = y_smote
    print("Using SMOTENC-balanced dataset for training.")
except:
    X_train_model = X_train[selected_features]
    y_train_model = y_train
    print("SMOTE not applied — using original training dataset.")


# Use same feature subset for test data
X_test_model = X_test[selected_features]
y_test_model = y_test

#DECISION TREE

dt_model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)

dt_model.fit(X_train_model, y_train_model)

y_pred_dt = dt_model.predict(X_test_model)

print("\n===== DECISION TREE RESULTS =====\n")
print("Accuracy:", accuracy_score(y_test_model, y_pred_dt))

print("\nClassification Report (Decision Tree):\n")
print(classification_report(y_test_model, y_pred_dt))

#RANDOM FOREST
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)

rf_model.fit(X_train_model, y_train_model)

y_pred_rf = rf_model.predict(X_test_model)

print("\n===== RANDOM FOREST RESULTS =====\n")
print("Accuracy:", accuracy_score(y_test_model, y_pred_rf))

print("\nClassification Report (Random Forest):\n")
print(classification_report(y_test_model, y_pred_rf))

###################COMPARISON

from sklearn.metrics import precision_score, recall_score, f1_score

print("\n==============================")
print(" STEP 7 — MODEL COMPARISON")
print("==============================\n")

# -------- Decision Tree Metrics --------
dt_accuracy = accuracy_score(y_test_model, y_pred_dt)
dt_precision = precision_score(y_test_model, y_pred_dt, average='weighted')
dt_recall = recall_score(y_test_model, y_pred_dt, average='weighted')
dt_f1 = f1_score(y_test_model, y_pred_dt, average='weighted')

# -------- Random Forest Metrics --------
rf_accuracy = accuracy_score(y_test_model, y_pred_rf)
rf_precision = precision_score(y_test_model, y_pred_rf, average='weighted')
rf_recall = recall_score(y_test_model, y_pred_rf, average='weighted')
rf_f1 = f1_score(y_test_model, y_pred_rf, average='weighted')


# -------- Comparison Table --------
comparison_df = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Accuracy": [dt_accuracy, rf_accuracy],
    "Precision": [dt_precision, rf_precision],
    "Recall": [dt_recall, rf_recall],
    "F1-Score": [dt_f1, rf_f1]
})

print("\nMODEL PERFORMANCE COMPARISON:\n")
print(comparison_df)

########################MODEL
import joblib
import json

# Save Random Forest as deployment model
joblib.dump(rf_model, "C:/removal2/App/rf_promotion_status.pkl")

# Save selected features
with open("C:/removal2/App/selected_features.json", "w") as f:
    json.dump(selected_features, f)

# Save target label encoder (for decoding predictions)
joblib.dump(le_target, "C:/removal2/App/promotion_status_label_encoder.pkl")

# Save categorical encoders (used in preprocessing)
joblib.dump(encoders, "C:/removal2/App/categorical_encoders.pkl")

print("\nModel & preprocessing assets saved successfully.")

print("\nModel Predictors:")
for f in selected_features:
    print("•", f)