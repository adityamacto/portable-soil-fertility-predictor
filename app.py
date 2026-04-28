from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# ----------------------------
# LOAD DATASET
# ----------------------------
data = pd.read_csv('dataset/balanced_sensor_dataset_NPK.csv')
data.columns = ['Nitrogen', 'Phosphorous', 'Potassium', 'pH', 'Target']

data['Target'] = data['Target'].map({
    'Not_good_for_farming': 0,
    'Good_for_farming': 1
})

X = data[['Nitrogen', 'Phosphorous', 'Potassium', 'pH']]
y = data['Target']

# ----------------------------
# TRAIN MODEL (ONLY ONCE)
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Model Accuracy: {accuracy*100:.2f}%")

# ----------------------------
# ROUTES
# ----------------------------
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        N = int(request.form['Nitrogen'])
        P = int(request.form['Phosphorous'])
        K = int(request.form['Potassium'])
        ph = float(request.form['pH'])

        # Input validation
        if not (0 <= N <= 100 and 0 <= P <= 100 and 0 <= K <= 100 and 3 <= ph <= 10):
            return "Invalid input range"

        values = [[N, P, K, ph]]
        prediction = model.predict(values)[0]

        result = "Good_for_farming" if prediction == 1 else "Not_good_for_farming"

        # Suggestions
        suggestions = []

        if N < 50:
            suggestions.append("Add Nitrogen fertilizer (Urea)")
        if P < 40:
            suggestions.append("Add Phosphorous fertilizer (DAP/SSP)")
        if K < 40:
            suggestions.append("Add Potassium fertilizer (MOP)")
        if ph < 5.5:
            suggestions.append("Soil is acidic, add lime")
        elif ph > 7:
            suggestions.append("Soil is alkaline, add organic matter")

        if not suggestions:
            suggestions.append("Soil conditions are optimal")

        return render_template(
            'resultpred.html',
            prediction=result,
            suggestions=" | ".join(suggestions),
            N=N, P=P, K=K, ph=ph
        )

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == '__main__':
    app.run(debug=True)