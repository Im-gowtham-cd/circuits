from flask import Flask, render_template, send_from_directory
import joblib
import json
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Use the Agg backend for non-interactive plotting
import matplotlib.pyplot as plt

app = Flask(__name__)

MODEL_PATH = 'model.joblib'
ANALYTICS_PATH = 'analytics.json'
DATA_PATH = 'circuits.csv' # We'll need this to generate some plots

# Load model and analytics
try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data['model']
    preprocessor = model_data['preprocessor']
    label_encoder = model_data['label_encoder']
    with open(ANALYTICS_PATH, 'r') as f:
        analytics = json.load(f)
    print("Model and analytics loaded successfully.")
except Exception as e:
    print(f"Error loading model or analytics: {e}")
    model = None
    preprocessor = None
    label_encoder = None
    analytics = None

# Load data for visualizations
try:
    circuits_df = pd.read_csv(DATA_PATH, encoding='latin-1')
    print("Circuits data loaded successfully for visualizations.")
except Exception as e:
    print(f"Error loading circuits data for visualizations: {e}")
    circuits_df = None

def generate_plots():
    if circuits_df is None:
        print("Cannot generate plots: circuits_df is None.")
        return

    # Bar Chart: Circuits by Country
    plt.figure(figsize=(10, 6))
    circuits_df['country'].value_counts().plot(kind='bar')
    plt.title('Number of Circuits by Country')
    plt.xlabel('Country')
    plt.ylabel('Number of Circuits')
    plt.tight_layout()
    plt.savefig(os.path.join('static', 'bar_chart.png'))
    plt.close()

    # Pie Chart: Top Localities
    plt.figure(figsize=(8, 8))
    circuits_df['locality'].value_counts().head(10).plot(kind='pie', autopct='%1.1f%%')
    plt.title('Top 10 Localities by Circuit Count')
    plt.ylabel('') # Hide the default 'locality' label
    plt.tight_layout()
    plt.savefig(os.path.join('static', 'pie_chart.png'))
    plt.close()

    # Scatter Plot: Latitude vs Longitude
    plt.figure(figsize=(10, 6))
    plt.scatter(circuits_df['long'], circuits_df['lat'], alpha=0.7)
    plt.title('Circuit Locations (Latitude vs Longitude)')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join('static', 'scatter_plot.png'))
    plt.close()

# Generate plots when the app starts
if circuits_df is not None:
    generate_plots()

@app.route('/')
def index():
    return render_template('index.html', analytics=analytics)

if __name__ == '__main__':
    app.run()