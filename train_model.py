import pandas as pd
import re
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# 1. Load dataset
df = pd.read_csv("Dataset.csv", sep="\t")

print("Dataset loaded successfully!")
print("Total records:", len(df))

print("\nDataset columns:")
print(df.columns.tolist())

print("\nFirst 10 records:")
print(df.head(10))

print("\nMissing values:")
print(df[["comment", "label"]].isnull().sum())

print("\nSentiment distribution:")
print(df["label"].value_counts())

# 2. Text preprocessing
def clean(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


df["cleaned"] = df["comment"].apply(clean)

# Remove empty comments and invalid labels
df = df[df["cleaned"] != ""]
df = df[df["label"].isin(["Positive", "Negative", "Neutral"])]

# Check label distribution
print("\nSentiment distribution:")
print(df["label"].value_counts())


# 3. Input and output
X = df["cleaned"]
y = df["label"]


# 4. TF-IDF
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_tfidf = vectorizer.fit_transform(X)


# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6. Train SVM model
model = SVC(
    kernel="linear",
    class_weight="balanced"
)

model.fit(X_train, y_train)


# 7. Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# 8. Save model
with open("Model.pkl", "wb") as file:
    pickle.dump(model, file)


# 9. Save vectorizer
with open("Vectorize.pkl", "wb") as file:
    pickle.dump(vectorizer, file)


print("\nModel training completed!")
print("Model saved as Model.pkl")
print("Vectorizer saved as Vectorize.pkl")