# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
import joblib 
import json
import os
from datetime import datetime

DATA_PATH = 'circuits.csv'
MODEL_PATH = 'model.joblib'
ANALYTICS_PATH = 'analytics.json'

def train_and_save_model():
    """Trains the model, saves it, and saves the analytics."""
    try:
        # 1. Load Data
        if not os.path.exists(DATA_PATH):
            print(f"Error: {DATA_PATH} not found. Please create the dataset file.")
            return

        data = pd.read_csv(DATA_PATH, encoding='latin-1')

        # Define features (X) and target (y)
        # Assuming 'country' is the target variable
        # 'lat', 'long' are numerical features
        # 'locality', 'name' are categorical features
        # 'circuit_id', 'Wikipedia_url' are dropped as they are identifiers or not relevant for training

        X = data[['lat', 'long', 'locality', 'name']]
        y = data['country']

        # Identify categorical and numerical columns
        categorical_features = ['locality', 'name']
        numerical_features = ['lat', 'long']

        # Create a column transformer for one-hot encoding
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
            ],
            remainder='passthrough'  # Keep numerical features as they are
        )

        # Apply preprocessing to features
        X = preprocessor.fit_transform(X).toarray()

        # Encode the target variable
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

        # 2. Train Model
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        model = LogisticRegression(solver='liblinear')
        model.fit(X_train, y_train)

        # 3. Evaluate and Save Analytics
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        analytics = {
            "model_name": "Simple Logistic Regression",
            "training_accuracy": round(accuracy, 4),
            "total_samples": len(data),
            "training_samples": len(X_train),
            "testing_samples": len(X_test),
            "feature_names": preprocessor.get_feature_names_out().tolist(),
            "target_classes": label_encoder.classes_.tolist(),
            "last_trained": datetime.now().isoformat()
        }

        with open(ANALYTICS_PATH, "w") as f:
            json.dump(analytics, f, indent=4)
        
        # 4. Save Model and Preprocessor
        joblib.dump({'model': model, 'preprocessor': preprocessor, 'label_encoder': label_encoder}, MODEL_PATH)

        print(f"--- Training Complete ---")
        print(f"Accuracy: {analytics['training_accuracy']}")
        print(f"Model saved to: {MODEL_PATH}")
        print(f"Analytics saved to: {ANALYTICS_PATH}")
        
    except Exception as e:
        print(f"An error occurred during training: {e}")

if __name__ == "__main__":
    train_and_save_model()