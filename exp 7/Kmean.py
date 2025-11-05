# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
from tkinter import filedialog
import tkinter as tk

# Create a root window and hide it
root = tk.Tk()
root.withdraw()
root.wm_attributes('-topmost', 1)

print("Please select the diabetes.csv file...")
# File dialog to select CSV file
file_path = filedialog.askopenfilename(
    title="Select diabetes.csv file",
    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
)

if not file_path:
    print("No file selected. Exiting...")
    exit()

# Load your dataset
try:
    df = pd.read_csv(file_path)
    print(f"Dataset loaded successfully: {df.shape}")
except Exception as e:
    print(f"Error loading file: {e}")
    exit()

# Display first few rows
print("Dataset Preview:")
print(df.head())

# Check for null values
print("\nMissing values per column:")
print(df.isnull().sum())

# Data preprocessing - handle zeros in medical data
# These columns shouldn't have zero values in real medical data
zero_not_allowed = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_not_allowed:
    if col in df.columns:
        df[col] = df[col].replace(0, np.nan)
        df[col].fillna(df[col].mean(), inplace=True)

# Feature selection (exclude target variable 'Outcome' if present)
if 'Outcome' in df.columns:
    features = [col for col in df.columns if col != 'Outcome']
else:
    features = df.select_dtypes(include=[np.number]).columns.tolist()

print(f"\nFeatures selected for clustering: {features}")
X = df[features]

# Data scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method to find optimal K
wcss = []
K = range(1, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the Elbow graph
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
plt.plot(K, wcss, 'o-b', linewidth=2, markersize=8)
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
plt.title("Elbow Method for Optimal k")
plt.grid(True, alpha=0.3)

# Fit K-Means with chosen k (for example, k=3)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
df["Cluster"] = labels

# Choose two most important features for visualization
# Using first two features, but you can change this
if len(features) >= 2:
    x_feature = features[0]
    y_feature = features[1]
    x_idx = 0
    y_idx = 1
else:
    print("Not enough features for 2D visualization")
    x_feature = features[0]
    y_feature = features[0]
    x_idx = 0
    y_idx = 0

# Plot clusters
plt.subplot(1, 2, 2)
colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'gray', 'olive', 'cyan']
for i in range(k):
    cluster_points = X_scaled[labels == i]
    plt.scatter(cluster_points[:, x_idx], cluster_points[:, y_idx], 
               c=colors[i], label=f'Cluster {i}', s=50, alpha=0.7)

# Plot centroids
centroids = kmeans.cluster_centers_
plt.scatter(centroids[:, x_idx], centroids[:, y_idx], 
           c='black', marker='x', s=200, linewidths=3, label='Centroids')

plt.xlabel(f'{x_feature} (Scaled)')
plt.ylabel(f'{y_feature} (Scaled)')
plt.title(f'K-Means Clustering (k={k})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Show cluster counts
print(f"\nCluster distribution for k={k}:")
cluster_counts = df["Cluster"].value_counts().sort_index()
print(cluster_counts)

# Show cluster statistics
print(f"\nCluster Statistics:")
for i in range(k):
    cluster_data = df[df["Cluster"] == i][features]
    print(f"\nCluster {i} (n={len(cluster_data)}):")
    print(cluster_data.mean().round(2))

# Save clustered data
output_file = "diabetes_clustered.csv"
df.to_csv(output_file, index=False)
print(f"\nClustered data saved as '{output_file}'")

# Calculate silhouette score for evaluation
from sklearn.metrics import silhouette_score
silhouette_avg = silhouette_score(X_scaled, labels)
print(f"Average Silhouette Score: {silhouette_avg:.3f}")

root.destroy()