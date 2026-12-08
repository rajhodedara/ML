import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
df = pd.read_csv("salaries.csv")

# Separate features and target
X = df.drop('salary_more_then_100k', axis=1)
y = df['salary_more_then_100k']

# Encode categorical data
X = pd.get_dummies(X, dtype=int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Create and train model
model = DecisionTreeClassifier(
    criterion='entropy', random_state=42
)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Visualize decision tree
plt.figure(figsize=(16, 8))
plot_tree(model, feature_names=list(X.columns),
          class_names=['No', 'Yes'], filled=True)
plt.show()

# Predict for a new employee
new = pd.DataFrame([['google', 'computer programmer', 'masters']],
                   columns=['company', 'job', 'degree'])

new = pd.get_dummies(new, dtype=int)
new = new.reindex(columns=X.columns, fill_value=0)

print("Prediction:", model.predict(new))
