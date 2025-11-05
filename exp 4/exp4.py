# Decision Tree and Naive Bayes Classification on Diabetes Dataset
# Output code format and display as per your referenced images

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Load the diabetes dataset
df = pd.read_csv("C:\\Users\\Yash Chikhale\\OneDrive\\Desktop\\DMBI\\archive (2)\\diabetes.csv")# update path if needed

# Data cleaning: Replace zeros with NaN for relevant columns
zero_not_allowed = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_not_allowed:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].mean(), inplace=True)

# Features and target
features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
target = 'Outcome'

# Decision Tree Classifier (as shown in image 2)
df_classified = df.dropna(subset=features + [target]).copy()
le = LabelEncoder()
df_classified['outcome_encoded'] = le.fit_transform(df_classified[target])
X = df_classified[features]
y = df_classified['outcome_encoded']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
dt_classifier = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_classifier.fit(X_train, y_train)

y_pred_dt = dt_classifier.predict(X_test)
accuracy_dt = accuracy_score(y_test, y_pred_dt)
print(f"Accuracy of the Decision Tree classifier with max_depth=3: {accuracy_dt:.2f}")

plt.figure(figsize=(18,10))
plot_tree(dt_classifier, filled=True, feature_names=features, class_names=['No Diabetes', 'Diabetes'], fontsize=10)
plt.title("Decision Tree (max_depth=3) - Diabetes Dataset")
plt.show()

# Naive Bayes Classifier (as shown in image 3 & 4)
nb_classifier = GaussianNB()
nb_classifier.fit(X_train, y_train)
y_pred_nb = nb_classifier.predict(X_test)

unique_classes_in_test = np.unique(np.concatenate((y_test, y_pred_nb)))
target_names_subset = ['No Diabetes', 'Diabetes']

print("Classification Report - Naive Bayes (Diabetes):")
print(classification_report(y_test, y_pred_nb, labels=[0, 1], target_names=target_names_subset, zero_division=0))
cm_nb = confusion_matrix(y_test, y_pred_nb, labels=unique_classes_in_test)

plt.figure(figsize=(8,6))
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Blues', xticklabels=target_names_subset, yticklabels=target_names_subset)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - Naive Bayes (Diabetes)')
plt.show()