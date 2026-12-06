
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Training data
X = np.array([
    [1000, 2, 8],
    [1500, 3, 7],
    [2000, 4, 9],
    [2500, 4, 8],
    [3000, 5, 9],
    [3500, 5, 7]
])

y = np.array([40, 55, 75, 90, 110, 120])

# Linear Regression
linear = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

linear.fit(X, y)

# Ridge Regression
ridge = make_pipeline(
    StandardScaler(),
    Ridge(alpha=10)
)

ridge.fit(X, y)

# Predictions
print("Linear:", linear.predict([[2200, 4, 8]]))
print("Ridge:", ridge.predict([[2200, 4, 8]]))
