# Sentiment Analysis of YouTube Comments

A machine learning web app that classifies YouTube comments as positive, negative or neutral.

## Tech Stack
Python, Flask, Scikit-learn (TF-IDF + SVC), Pandas, HTML/CSS

## Project Files
- app.py : Flask web application
- train_model.py : trains the model
- model.pkl, vectorize.pkl : saved model and TF-IDF vectorizer
- youtube_comments.py : collects comments
- Dataset.csv : dataset used for training

## How to Run
1. Install requirements: pip install flask scikit-learn pandas
2. Train the model: python train_model.py
3. Start the app: python app.py
4. Open http://127.0.0.1:5000 in your browser

## Author
Pavithra Srinivasan
MCA, Vivekanandha College of Arts & Sciences for Women, Salem
