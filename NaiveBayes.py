
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Emails
X = [
    "Win free prize now",
    "Claim your free gift",
    "Congratulations you won prize",
    "Free money offer",
    "Meeting scheduled tomorrow",
    "Please attend the meeting",
    "Project discussion today",
    "Your assignment is pending",
    "Let's meet tomorrow",
    "Please submit your project"
]

# 0 = Not Spam, 1 = Spam
y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

# Convert text into numerical features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model
model = MultinomialNB()

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Actual:", y_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# Predict a new email
new_email = ["Win free money prize"]
new_email_vector = vectorizer.transform(new_email)

print("New email prediction:", model.predict(new_email_vector))
print("Probabilities:", model.predict_proba(new_email_vector))