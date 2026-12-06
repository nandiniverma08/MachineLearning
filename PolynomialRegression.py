
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

# Input data
X = np.array([[1], [2], [3], [4], [5]])

# Output data
Y = np.array([2, 5, 10, 17, 26])

# Create Polynomial Regression model
model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)

# Train model
model.fit(X, Y)

# Prediction
prediction = model.predict([[6]])

print("Prediction:", prediction)
