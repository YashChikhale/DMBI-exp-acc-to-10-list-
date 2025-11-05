# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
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

# Apply Agglomerative Clustering with 3 clusters
n_clusters = 3
print(f"\nApplying Agglomerative Clustering with {n_clusters} clusters...")
agg_cluster = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
labels = agg_cluster.fit_predict(X_scaled)

# Add cluster labels to dataset
df["Cluster"] = labels

# Create the visualization
print("\nCreating visualizations...")
plt.style.use('default')  # Reset any style changes
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Left plot: Dendrogram for Agglomerative Clustering
print("Generating dendrogram...")

# Sample data for dendrogram to avoid overcrowding
sample_size = min(50, len(X_scaled))  # Use smaller sample for clearer dendrogram
sample_indices = np.random.choice(len(X_scaled), sample_size, replace=False)
X_sample = X_scaled[sample_indices]

try:
    linkage_matrix = linkage(X_sample, method='ward')
    dendro = dendrogram(linkage_matrix, ax=ax1, leaf_rotation=90, leaf_font_size=8)
    ax1.set_title("Dendrogram for Agglomerative Clustering", fontsize=14, fontweight='bold')
    ax1.set_xlabel("Sample Index", fontsize=12)
    ax1.set_ylabel("Distance", fontsize=12)
    ax1.grid(True, alpha=0.3)
except Exception as e:
    print(f"Error creating dendrogram: {e}")
    ax1.text(0.5, 0.5, f"Dendrogram Error:\n{str(e)}", 
             ha='center', va='center', transform=ax1.transAxes)
    ax1.set_title("Dendrogram (Error)", fontsize=14)

# Right plot: Cluster visualization using first two features
print("Creating cluster scatter plot...")
x_feature = features[0]
y_feature = features[1]

# Define colors for clusters
colors = ['red', 'blue', 'orange', 'green', 'purple', 'brown']
markers = ['o', 's', '^', 'D', 'v', '<']

try:
    for i in range(n_clusters):
        cluster_mask = labels == i
        cluster_points = X_scaled[cluster_mask]
        if len(cluster_points) > 0:  # Check if cluster has points
            ax2.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                       c=colors[i], marker=markers[i], s=60, alpha=0.7, 
                       label=f'Cluster {i}', edgecolors='black', linewidth=0.5)
    
    ax2.set_xlabel(f'{x_feature} (Standardized)', fontsize=12)
    ax2.set_ylabel(f'{y_feature} (Standardized)', fontsize=12)
    ax2.set_title(f"Agglomerative Clustering (n={n_clusters})", fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Set reasonable axis limits
    x_margin = (X_scaled[:, 0].max() - X_scaled[:, 0].min()) * 0.1
    y_margin = (X_scaled[:, 1].max() - X_scaled[:, 1].min()) * 0.1
    ax2.set_xlim(X_scaled[:, 0].min() - x_margin, X_scaled[:, 0].max() + x_margin)
    ax2.set_ylim(X_scaled[:, 1].min() - y_margin, X_scaled[:, 1].max() + y_margin)
    
except Exception as e:
    print(f"Error creating scatter plot: {e}")
    ax2.text(0.5, 0.5, f"Scatter Plot Error:\n{str(e)}", 
             ha='center', va='center', transform=ax2.transAxes)
    ax2.set_title("Cluster Plot (Error)", fontsize=14)

# Adjust layout and show
plt.tight_layout()
plt.show()

# ----- Cluster Analysis -----
print(f"\n=== Cluster Analysis (k={n_clusters}) ===")
print("Cluster distribution:")
cluster_counts = df["Cluster"].value_counts().sort_index()
print(cluster_counts)

print(f"\nCluster Statistics:")
for i in range(n_clusters):
    cluster_data = df[df["Cluster"] == i][features]
    if len(cluster_data) > 0:
        print(f"\nCluster {i} (n={len(cluster_data)}):")
        print("Mean values:")
        print(cluster_data.mean().round(2))

# Calculate silhouette score
try:
    silhouette_avg = silhouette_score(X_scaled, labels)
    print(f"\nSilhouette Score: {silhouette_avg:.3f}")
except Exception as e:
    print(f"\nError calculating silhouette score: {e}")

# Save clustered dataset
try:
    output_file = "diabetes_agglomerative_clustered.csv"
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

# Clean up tkinter if used
if USE_DIALOG:
    try:
        root.destroy()
    except:
        pass

print("\nScript completed successfully!")