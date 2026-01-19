import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, request, jsonify

# تجهيز 300 سجل وهمي (Dummy Dataset)
data = {
    'age': np.random.randint(18, 80, 300),
    'weight': np.random.randint(50, 120, 300),
    'chronic': np.random.randint(0, 2, 300),
    'symptoms': np.random.randint(1, 10, 300),
    'target': np.random.randint(0, 2, 300)
}
df = pd.DataFrame(data)

# تدريب النموذج (Random Forest)
X = df.drop('target', axis=1)
y = df['target']
model = RandomForestClassifier()
model.fit(X, y)

# إعداد الـ API
app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.json
    features = np.array([[user_input['age'], user_input['weight'], user_input['chronic'], user_input['symptoms']]])
    res = model.predict(features)[0]
    return jsonify({'disease_probability': int(res)})

if __name__ == '__main__':
    app.run(port=5000)