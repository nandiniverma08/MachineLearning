
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

# Features: Income, Credit Score
X = np.array([
    [80, 750], [90, 800], [30, 500],
    [40, 550], [100, 850], [25, 450],
    [70, 720], [35, 480], [85, 780],
    [20, 400], [95, 820], [45, 600]
])

# 0 = Rejected, 1 = Approved
y = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0])


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create KNN model
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)


# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Actual:", y_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# Predict new customer
new_customer = np.array([[75, 760]])

print("Prediction:", model.predict(new_customer))
print("Probabilities:", model.predict_proba(new_customer))