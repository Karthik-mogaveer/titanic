from flask import Flask, render_template, request
from sklearn.linear_model import LogisticRegression
import numpy as np

app = Flask(__name__)

# Dummy model setup
model = LogisticRegression()
model.coef_ = np.array([[1, -0.5, 0.2]])
model.intercept_ = np.array([-0.1])
model.classes_ = np.array([0, 1])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    pclass = int(request.form['pclass'])
    age = float(request.form['age'])
    sex = 1 if request.form['sex'] == 'male' else 0

    features = np.array([[pclass, age, sex]])
    prediction = model.predict(features)
    result = 'Survived' if prediction[0] == 1 else 'Did Not Survive'

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
