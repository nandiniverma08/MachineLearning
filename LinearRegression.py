
import numpy as np
from sklearn.linear_model import LinearRegression

# Training data
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([3, 4, 5, 6, 7])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict salary for 6 years experience
prediction = model.predict([[6]])

print("Weight:", model.coef_)
print("Bias:", model.intercept_)
print("Predicted Salary:", prediction)
