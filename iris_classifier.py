from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Dataset load karo
iris = load_iris()
X = iris.data
y = iris.target

# 80% data model seekhega, 20% test hoga
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model train karo
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Model test karo
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Ek naye flower ka prediction
new_flower = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(new_flower)[0]

print("Predicted flower:", iris.target_names[prediction])