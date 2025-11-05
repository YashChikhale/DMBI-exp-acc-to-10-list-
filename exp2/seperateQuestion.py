import pandas as pd

# Load the dataset
df_original = pd.read_csv('Data.csv')

# 1. Handle missing values (on age with median)
df_missing_handled = df_original.copy()
df_missing_handled['Age'] = df_missing_handled['Age'].fillna(df_missing_handled['Age'].median())
print("Step 1: Missing values handled (Age filled with median):")
print(df_missing_handled, end="\n\n")

# 2. Remove duplicates
df_no_duplicates = df_missing_handled.drop_duplicates()
print("Step 2: Duplicates removed:")
print(df_no_duplicates, end="\n\n")

# 3. Encode categorical variables
# One-hot encoding for 'Country'
country_encoded = pd.get_dummies(df_no_duplicates['Country'], prefix='Country')
# Label encoding for 'Purchased'
purchased_encoded = df_no_duplicates['Purchased'].map({'No': 0, 'Yes': 1}).to_frame()
print("Step 3: Encoded categorical variables ('Country' one-hot, 'Purchased' label):")
print(country_encoded.head())
print(purchased_encoded.head(), end="\n\n")

# 4. Fix datatypes (salary as float)
df_fixed_types = df_no_duplicates.copy()
df_fixed_types['Salary'] = pd.to_numeric(df_fixed_types['Salary'], errors='coerce')
print("Step 4: Salary column as float:")
print(df_fixed_types.dtypes, end="\n\n")

# 5. Handle outliers (e.g., age > 100)
df_no_outliers = df_fixed_types[df_fixed_types['Age'] <= 100]
print("Step 5: Outliers removed (Age > 100):")
print(df_no_outliers, end="\n\n")

# Optionally, save the final result to a CSV
df_final = df_no_outliers.drop(['Country', 'Purchased'], axis=1)
df_final = pd.concat([df_final, country_encoded, purchased_encoded], axis=1)
df_final.to_csv('Data_cleaned_stepwise.csv', index=False)
print("Final processed data saved to 'Data_cleaned_stepwise.csv'.")