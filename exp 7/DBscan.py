# DBSCAN Clustering Algorithm
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Try to import tkinter, if not available use manual file path
try:
    from tkinter import filedialog
    import tkinter as tk
    USE_DIALOG = True
except ImportError:
    USE_DIALOG = False
    print("tkinter not available, using manual file path")

# File selection
if USE_DIALOG:
    # Create a root window and hide it
    root = tk.Tk()
    root.withdraw()
    root.wm_attributes('-topmost', 1)
    
    print("Please select the diabetes.csv file...")
    file_path = filedialog.askopenfilename(
        title="Select diabetes.csv file",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    
    if not file_path:
        print("No file selected. Using default path...")
        file_path = "diabetes.csv"
else:
    # Manual file path - update this to your file location
    file_path = input("Enter the full path to your diabetes.csv file: ")

# Load dataset
try:
    df = pd.read_csv(file_path)
    print(f"Dataset loaded successfully: {df.shape}")
except FileNotFoundError:
    print(f"File not found: {file_path}")
    print("Please ensure the file exists and try again.")
    exit()
except Exception as e:
    print(f"Error loading file: {e}")
    exit()

# Preview data
print("\nDataset Preview:")
print(df.head())
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Data preprocessing - handle zeros in medical data
zero_not_allowed = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_not_allowed:
    if col in df.columns:
        df[col] = df[col].replace(0, np.nan)
        df[col].fillna(df[col].mean(), inplace=True)
        print(f"Replaced zeros with mean in column: {col}")

# Select features (exclude target variable 'Outcome' if present)
if 'Outcome' in df.columns:
    features = [col for col in df.columns if col != 'Outcome']
    print(f"\nExcluded 'Outcome' column from clustering")
else:
    features = df.select_dtypes(include=[np.number]).columns.tolist()

print(f"Features selected for clustering: {features}")

if len(features) < 2:
    print("Error: Need at least 2 features for clustering")
    exit()

X = df[features]

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"Data scaled successfully. Shape: {X_scaled.shape}")

# For visualization purposes, we'll use the first two features (like your image shows peer pressure vs academic pressure)
# You can modify these to use any two features you want
x_feature = features[0]  # This will be used as "Peer pressure" equivalent
y_feature = features[1]  # This will be used as "Academic pressure from home" equivalent

# Apply DBSCAN Clustering
# You may need to tune eps and min_samples based on your data
eps = 0.5  # Distance threshold
min_samples = 5  # Minimum samples in a neighborhood

print(f"\nApplying DBSCAN Clustering with eps={eps}, min_samples={min_samples}...")
dbscan = DBSCAN(eps=eps, min_samples=min_samples)
labels = dbscan.fit_predict(X_scaled)

# Add cluster labels to dataset
df["Cluster"] = labels

# Count clusters (excluding noise points labeled as -1)
unique_labels = set(labels)
n_clusters = len(unique_labels) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

print(f"Number of clusters: {n_clusters}")
print(f"Number of noise points: {n_noise}")

# Create the visualization
print("\nCreating DBSCAN visualization...")
plt.figure(figsize=(10, 8))

# Define colors for clusters (matching your image style)
colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']

# Plot each cluster
for i, label in enumerate(unique_labels):
    if label == -1:
        # Noise points in gray
        cluster_mask = labels == label
        cluster_points = X_scaled[cluster_mask]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                   c='lightgray', marker='x', s=50, alpha=0.6, 
                   label=f'Noise')
    else:
        cluster_mask = labels == label
        cluster_points = X_scaled[cluster_mask]
        color_idx = label % len(colors)
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                   c=colors[color_idx], s=60, alpha=0.8, 
                   label=f'Cluster {label}', edgecolors='black', linewidth=0.5)

# Customize the plot to match your image
plt.xlabel('Peer pressure', fontsize=12)
plt.ylabel('Academic pressure from home', fontsize=12)
plt.title('DBSCAN Clustering', fontsize=16, fontweight='bold')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)

# Set axis limits similar to your image
plt.xlim(-2.5, 2.0)
plt.ylim(-1.5, 1.5)

# Add border around the plot
ax = plt.gca()
for spine in ax.spines.values():
    spine.set_linewidth(2)
    spine.set_color('black')

plt.tight_layout()
plt.show()

# ----- Cluster Analysis -----
print(f"\n=== DBSCAN Cluster Analysis ===")
print("Cluster distribution:")
cluster_counts = pd.Series(labels).value_counts().sort_index()
print(cluster_counts)

print(f"\nCluster Statistics:")
for label in unique_labels:
    if label != -1:  # Skip noise points for statistics
        cluster_data = df[df["Cluster"] == label][features]
        if len(cluster_data) > 0:
            print(f"\nCluster {label} (n={len(cluster_data)}):")
            print("Mean values:")
            print(cluster_data.mean().round(2))

# Calculate silhouette score (only if we have actual clusters)
try:
    if n_clusters > 1:
        # Remove noise points for silhouette calculation
        non_noise_mask = labels != -1
        if np.sum(non_noise_mask) > 1:
            silhouette_avg = silhouette_score(X_scaled[non_noise_mask], labels[non_noise_mask])
            print(f"\nSilhouette Score (excluding noise): {silhouette_avg:.3f}")
        else:
            print("\nNot enough non-noise points for silhouette score")
    else:
        print("\nNot enough clusters for silhouette score")
except Exception as e:
    print(f"\nError calculating silhouette score: {e}")

# Save clustered dataset
try:
    output_file = "diabetes_dbscan_clustered.csv"
    df.to_csv(output_file, index=False)
    print(f"\nClustered data saved as '{output_file}'")
except Exception as e:
    print(f"\nError saving file: {e}")

# Show cluster summary
if 'Outcome' in df.columns:
    try:
        print(f"\nCluster vs Outcome Analysis:")
        cluster_outcome = pd.crosstab(df['Cluster'], df['Outcome'], margins=True)
        print(cluster_outcome)
    except Exception as e:
        print(f"Error in cluster vs outcome analysis: {e}")

# Parameter tuning suggestions
print(f"\n=== Parameter Tuning Suggestions ===")
print(f"Current parameters: eps={eps}, min_samples={min_samples}")
print(f"Results: {n_clusters} clusters, {n_noise} noise points")

if n_clusters == 0:
    print("Suggestion: Try reducing eps value for tighter clusters")
elif n_noise > len(X_scaled) * 0.1:  # More than 10% noise
    print("Suggestion: Try reducing eps or min_samples to reduce noise")
elif n_clusters == 1:
    print("Suggestion: Try reducing eps value to create more clusters")

# Clean up tkinter if used
if USE_DIALOG:
    try:
        root.destroy()
    except:
        pass

print("\nDBSCAN clustering completed successfully!")