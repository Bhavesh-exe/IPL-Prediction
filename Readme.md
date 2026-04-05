# IPL Win Probability Predictor

A machine learning app that predicts IPL match win 
probability in real-time based on current match situation.

## Live Demo
[Click here to try the app](https://ipl-winprediction.streamlit.app/)

## Features
- Predicts win probability for both teams
- Based on current score, wickets, overs, required rate
- Trained on IPL data from 2008-2022
- XGBoost model with 99%+ accuracy

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn, XGBoost
- Streamlit for deployment

## Model Performance
- Algorithm: XGBoost Classifier
- Accuracy: 99.74%
- Trained on: 1000 data points

## Run Locally

pip install -r requirements.txt
streamlit run app.py

