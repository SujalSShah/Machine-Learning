import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from collections import Counter
 
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
 
for k in (3,5,7):
    model = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"K={k}, accuracy={accuracy_score(y_test, pred):.3f}")
 
# Manual Euclidean distances for the first test sample
sample = X_test[0]
distances = np.sqrt(np.sum((X_train - sample) ** 2, axis=1))
nearest = np.argsort(distances)[:5]
print("\nFirst test sample:", sample)
print("Five nearest training samples (distance, class):")
for i in nearest:
    print(f"{distances[i]:.3f}", iris.target_names[y_train[i]])
