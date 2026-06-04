# Student Performance Prediction System

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv(r"D:\applied_ai\student_data.csv")

print("First 5 Records")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# -------------------------------
# Preprocessing
# -------------------------------

encoder = LabelEncoder()
df['Result'] = encoder.fit_transform(df['Result'])
# Pass = 1, Fail = 0

# Features and Target
X = df[['StudyHours', 'Attendance', 'PreviousScore']]
y = df['Result']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Train Model
# -------------------------------

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

# -------------------------------
# Prediction
# -------------------------------

y_pred = model.predict(X_test)

# -------------------------------
# Evaluation
# -------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# -------------------------------
# User Input Prediction
# -------------------------------

print("\n----- Student Performance Prediction -----")

study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance (%): "))
previous_score = float(input("Enter Previous Score: "))

import pandas as pd

new_data = pd.DataFrame({
    'StudyHours': [study_hours],
    'Attendance': [attendance],
    'PreviousScore': [previous_score]
})

prediction = model.predict(new_data)

if prediction[0] == 1:
    print("\nPrediction: PASS")
else:
    print("\nPrediction: FAIL")