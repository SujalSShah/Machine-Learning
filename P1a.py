
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Train and evaluate KNN for different K values
for k in (3, 5, 7):
    model = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    print(f"K={k}, accuracy={accuracy_score(y_test, pred):.3f}")

# Train final model using K=5
model = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
model.fit(X_train, y_train)

# Accept flower measurements from user
print("\nEnter flower measurements:")

sl = float(input("Sepal length (cm): "))
sw = float(input("Sepal width (cm): "))
pl = float(input("Petal length (cm): "))
pw = float(input("Petal width (cm): "))

# Create input array
sample = np.array([[sl, sw, pl, pw]])

# Predict flower species
prediction = model.predict(sample)

print("\nPredicted flower species:",
      iris.target_names[prediction[0]])
