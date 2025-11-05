import pandas as pd
import tkinter as tk
from tkinter import filedialog

# Hide the main tkinter window
root = tk.Tk()
root.withdraw()

# Dialog box to select the CSV file
input_path = filedialog.askopenfilename(title="Select the input CSV file", filetypes=[("CSV Files", "*.csv")])
df = pd.read_csv(input_path)

# 1. Handle missing values (on age with median)
df['Age'] = df['Age'].fillna(df['Age'].median())

# 2. Remove duplicates
df = df.drop_duplicates()

# 3. Encode categorical variables
# One-hot encoding for 'Country'
country_encoded = pd.get_dummies(df['Country'], prefix='Country')
# Label encoding for 'Purchased'
purchased_encoded = df['Purchased'].map({'No': 0, 'Yes': 1}).to_frame()

# Print the encoded columns in the Terminal (as per Question 3)
print("Encoded 'Country' columns:")
print(country_encoded.head())
print("\nEncoded 'Purchased' column:")
print(purchased_encoded.head())

# 4. Fix datatypes (salary as float)
df['Salary'] = pd.to_numeric(df['Salary'], errors='coerce')

# 5. Handle outliers (eg age > 100)
df = df[df['Age'] <= 100]

# Remove the original categorical columns and add the encoded ones for the output CSV
df = df.drop(['Country', 'Purchased'], axis=1)
df = pd.concat([df, country_encoded, purchased_encoded], axis=1)

# Dialog box to select destination for output CSV file
output_path = filedialog.asksaveasfilename(title="Save the cleaned CSV as", defaultextension=".csv", filetypes=[("CSV Files", "*.csv")])
df.to_csv(output_path, index=False)
print(f"\nProcessed data saved to {output_path}")