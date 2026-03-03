import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

def main():
    print("Loading data...")
    # Read the data, suppressing DtypeWarning for mixed types in columns
    true_df = pd.read_csv('True.csv', low_memory=False)
    fake_df = pd.read_csv('Fake.csv', low_memory=False)
    
    # Add labels
    true_df['label'] = 1
    fake_df['label'] = 0
    
    # We only need title and text. Combine them as content
    # Handle NaN values just in case
    true_df['title'] = true_df['title'].fillna('')
    true_df['text'] = true_df['text'].fillna('')
    fake_df['title'] = fake_df['title'].fillna('')
    fake_df['text'] = fake_df['text'].fillna('')
    
    true_df['content'] = true_df['title'] + " " + true_df['text']
    fake_df['content'] = fake_df['title'] + " " + fake_df['text']
    
    # Select columns
    true_df = true_df[['content', 'label']]
    fake_df = fake_df[['content', 'label']]
    
    print("Combining datasets...")
    # Concat and shuffle
    df = pd.concat([true_df, fake_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print("Splitting data...")
    X = df['content']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("Training model...")
    # Logistic Regression usually gives very high accuracy for this problem (~98-99%)
    model = LogisticRegression(max_iter=500)
    model.fit(X_train_tfidf, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fake', 'True']))
    
    print("Saving model and vectorizer...")
    joblib.dump(model, 'model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    print("Done! Model and vectorizer saved as 'model.pkl' and 'vectorizer.pkl'.")

if __name__ == '__main__':
    main()
