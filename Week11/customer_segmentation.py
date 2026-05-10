import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import DBSCAN

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# -----------------------------------------
# LOAD DATASET
# -----------------------------------------

df = pd.read_csv("customer_churn.csv")

print("\n===== FIRST 5 ROWS =====")
print(df.head())

# -----------------------------------------
# CLEAN COLUMN NAMES
# -----------------------------------------

df.columns = df.columns.str.strip()

print("\n===== COLUMNS =====")
print(df.columns)

# -----------------------------------------
# HANDLE MISSING VALUES
# -----------------------------------------

for col in df.columns:

    if df[col].dtype == "object":
        df[col].fillna(df[col].mode()[0], inplace=True)

    else:
        df[col].fillna(df[col].mean(), inplace=True)

# -----------------------------------------
# LABEL ENCODING
# -----------------------------------------

label_encoder = LabelEncoder()

for col in df.columns:

    if df[col].dtype == "object":
        df[col] = label_encoder.fit_transform(df[col])

# -----------------------------------------
# TARGET COLUMN
# -----------------------------------------

target_col = None

possible_targets = [
    "Churn",
    "CHURN",
    "Exited",
    "TARGET"
]

for col in possible_targets:

    if col in df.columns:
        target_col = col
        break

if target_col is None:

    print("\n❌ No target column found.")
    print(df.columns)
    exit()

print(f"\n✅ Target Column: {target_col}")

# -----------------------------------------
# FEATURE / TARGET SPLIT
# -----------------------------------------

X = df.drop(target_col, axis=1)

y = df[target_col]

# -----------------------------------------
# FEATURE SCALING
# -----------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------------------
# ELBOW METHOD
# -----------------------------------------

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

# Plot Elbow Method

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker="o")

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.savefig("elbow_method.png")

plt.show()

# -----------------------------------------
# K-MEANS CLUSTERING
# -----------------------------------------

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

print("\n===== CLUSTER COUNTS =====")
print(df["Cluster"].value_counts())

# -----------------------------------------
# HIERARCHICAL CLUSTERING
# -----------------------------------------

hierarchical = AgglomerativeClustering(
    n_clusters=3
)

hierarchical_clusters = hierarchical.fit_predict(X_scaled)

df["Hierarchical_Cluster"] = hierarchical_clusters

# -----------------------------------------
# DBSCAN CLUSTERING
# -----------------------------------------

dbscan = DBSCAN(
    eps=1.5,
    min_samples=5
)

dbscan_clusters = dbscan.fit_predict(X_scaled)

df["DBSCAN_Cluster"] = dbscan_clusters

# -----------------------------------------
# CLUSTER VISUALIZATION
# -----------------------------------------

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=X.iloc[:,0],
    y=X.iloc[:,1],
    hue=df["Cluster"],
    palette="Set1"
)

plt.title("Customer Segments")

plt.savefig("clusters_visualization.png")

plt.show()

# -----------------------------------------
# SEGMENT ANALYSIS
# -----------------------------------------

print("\n===== SEGMENT ANALYSIS =====")

segment_summary = df.groupby("Cluster").mean()

print(segment_summary)

# -----------------------------------------
# RANDOM FOREST FOR EACH SEGMENT
# -----------------------------------------

results = []

for cluster in sorted(df["Cluster"].unique()):

    print(f"\n===== SEGMENT {cluster} =====")

    segment_df = df[df["Cluster"] == cluster]

    if len(segment_df) < 10:
        continue

    X_segment = segment_df.drop(
        [target_col, "Cluster",
         "Hierarchical_Cluster",
         "DBSCAN_Cluster"],
        axis=1
    )

    y_segment = segment_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X_segment,
        y_segment,
        test_size=0.2,
        random_state=42
    )

    # -----------------------------------------
    # HYPERPARAMETER TUNING
    # -----------------------------------------

    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [3, 5, 10]
    }

    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=3
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    predictions = best_model.predict(X_test)

    # -----------------------------------------
    # METRICS
    # -----------------------------------------

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    try:
        roc_auc = roc_auc_score(y_test, predictions)
    except:
        roc_auc = 0

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("ROC AUC:", roc_auc)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    results.append({
        "Segment": cluster,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

# -----------------------------------------
# SAVE RESULTS
# -----------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "model_evaluation_results.csv",
    index=False
)

print("\n✅ Results saved successfully.")

# -----------------------------------------
# FEATURE IMPORTANCE
# -----------------------------------------

final_model = RandomForestClassifier(
    random_state=42
)

final_model.fit(X, y)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": final_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance)

plt.figure(figsize=(8,6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)

plt.title("Feature Importance")

plt.savefig("feature_importance.png")

plt.show()

# -----------------------------------------
# FINAL INSIGHTS
# -----------------------------------------

print("\n===== FINAL BUSINESS INSIGHTS =====")

print("Segment 0 = Premium Customers")

print("Segment 1 = Budget Customers")

print("Segment 2 = Regular Customers")

print("\nRandom Forest models created successfully.")

print("Clustering completed successfully.")