
import numpy as np

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
# import matplotlib.pyplot as plt

# Features: Income, Credit Score
X = np.array([
    [80, 750],
    [90, 800],
    [30, 500],
    [40, 550],
    [100, 850],
    [25, 450],
    [70, 720],
    [35, 480],
    [85, 780],
    [20, 400]
])

# Target: 0 = Rejected, 1 = Approved
y = np.array([
    1,  # Income 80, Credit Score 750 → Approved
    1,  # 90, 800 → Approved
    0,  # 30, 500 → Rejected
    0,  # 40, 550 → Rejected
    1,  # 100, 850 → Approved
    0,  # 25, 450 → Rejected
    1,  # 70, 720 → Approved
    0,  # 35, 480 → Rejected
    1,  # 85, 780 → Approved
    0   # 20, 400 → Rejected
])

 

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Decision Tree
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Actual:", y_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# Visualize the tree
# plt.figure(figsize=(12, 7))
# plot_tree(
#     model,
#     feature_names=["Income", "Credit Score"],
#     class_names=["Rejected", "Approved"],
#     filled=True
# )
# plt.show()
