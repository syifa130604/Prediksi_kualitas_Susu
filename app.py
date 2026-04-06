from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Load data & Latih Model
try:
    df = pd.read_csv('milknew.csv')
    X = df.drop(['pH', 'Grade'], axis=1)
    y = df['pH']
    model = LinearRegression()
    model.fit(X, y)
except Exception as e:
    print(f"Error: {e}")

def buat_grafik(pred_val=None):
    # Ukuran grafik diperkecil (5x4) agar pas di kolom kanan
    plt.figure(figsize=(5, 4))
    y_pred_all = model.predict(X)
    
    plt.scatter(y, y_pred_all, color='purple', alpha=0.2, s=8)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', lw=2)
    
    if pred_val is not None:
        plt.scatter(pred_val, pred_val, color='yellow', edgecolor='black', s=120, zorder=5)
        plt.annotate(f"Hasil: {pred_val}", (pred_val, pred_val), xytext=(8, -8), 
                     textcoords='offset points', fontweight='bold', fontsize=9)

    plt.title("Akurasi Model", fontsize=10)
    plt.tight_layout()

    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    return plot_url

@app.route('/')
def index():
    return render_template('index.html', graph_url=buat_grafik())

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_data = [float(x) for x in request.form.values()]
        prediction = model.predict([np.array(input_data)])
        output = round(prediction[0], 2)
        return render_template('index.html', 
                               prediction_text=f'pH: {output}',
                               graph_url=buat_grafik(pred_val=output))
    except:
        return render_template('index.html', graph_url=buat_grafik())

if __name__ == "__main__":
    app.run(debug=True)