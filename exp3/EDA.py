# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load the dataset
# (Assuming you've already downloaded the file and know the path)
df = pd.read_csv('C:\\Users\\Yash Chikhale\\OneDrive\\Desktop\\DMBI\\archive (2)\\diabetes.csv')

# Step 3: Basic Inspection
print("First 5 rows of the dataset:")
print(df.head())
print("\nInfo about the dataset:")
print(df.info())
print("\nStatistical summary:")
print(df.describe())
print("\nMissing values in each column:")
print(df.isnull().sum())

# Step 4: Descriptive Statistics (already shown with describe above)

# Step 5: Target Variable Analysis
plt.figure(figsize=(6,4))
sns.countplot(x='Outcome', data=df)
plt.title('Diabetes Outcome Distribution (0 = No, 1 = Yes)')
plt.show()

# Step 6: Correlation Analysis
plt.figure(figsize=(10,8))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# Step 7: Feature Distribution Analysis
num_cols = df.select_dtypes(include=np.number).columns.tolist()
df[num_cols].hist(figsize=(12,8))
plt.suptitle("Histograms of Numerical Features", y=1.02)
plt.tight_layout()
plt.show()

# Boxplots by target
for col in num_cols:
    if col != 'Outcome':
        plt.figure(figsize=(6,4))
        sns.boxplot(x='Outcome', y=col, data=df)
        plt.title(f'{col} vs Outcome')
        plt.show()

# Step 8: Categorical Feature Analysis
# (This dataset is mostly numeric; let's create age groups as an example)
df['AgeGroup'] = pd.cut(df['Age'], bins=[20,30,40,50,60,70,80], labels=['21-30','31-40','41-50','51-60','61-70','71-80'])
plt.figure(figsize=(7,4))
sns.countplot(x='AgeGroup', hue='Outcome', data=df)
plt.title('Age Group vs Outcome')
plt.show()

# Step 9: Multivariate Visualization
selected_features = ['Glucose', 'BMI', 'Age', 'Insulin', 'Outcome']
sns.pairplot(df[selected_features], hue='Outcome', palette='Set2', diag_kind='kde')
plt.suptitle("Pairplot of Selected Features", y=1.02)
plt.show()

# Step 10: (Manual) Interpretation & Summary
print("""
Interpretation & Summary:
- Observe which features have different distributions for Outcome 0 and 1.
- Check for imbalance in the target variable.
- Look for strong correlations.
- Note any outliers (e.g., 0 values for blood pressure or insulin).
- These insights help in feature selection and data cleaning for ML.
""")