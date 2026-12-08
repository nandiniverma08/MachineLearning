
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Input: Transaction amount
X = np.array([
    [100], [200], [300], [400], [500],
    [5000], [6000], [7000], [8000], [9000]
])

# Output: 0 = Genuine, 1 = Fraud
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

# Train model
model.fit(X_train, y_train)

# Predict a new transaction
new_transaction = np.array([[7500]])

prediction = model.predict(new_transaction)
probability = model.predict_proba(new_transaction)

print("Prediction:", prediction)
print("Probability:", probability)
