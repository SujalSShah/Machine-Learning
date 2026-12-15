import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
 
digits = load_digits()
X = digits.data / 16.0
X_train, X_test, y_train, y_test = train_test_split(
    X, digits.target, test_size=0.2, random_state=42, stratify=digits.target)
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Test accuracy:", round(accuracy_score(y_test, pred), 4))
 
fig, axes = plt.subplots(3, 4, figsize=(9, 7))
for r in range(3):
    idx = r
    distances, neighbors = model.kneighbors([X_test[idx]], n_neighbors=3)
    axes[r, 0].imshow(X_test[idx].reshape(8, 8), cmap="gray")
    axes[r, 0].set_title(f"Test: {y_test[idx]}")
    for j, n in enumerate(neighbors[0]):
        axes[r, j+1].imshow(X_train[n].reshape(8, 8), cmap="gray")
        axes[r, j+1].set_title(f"Neighbor: {y_train[n]}")
for ax in axes.flat: ax.axis("off")
plt.tight_layout()
plt.show()
