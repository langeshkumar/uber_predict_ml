import numpy as np
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

modelfl = pickle.load(open('predictdata.pkl','rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=["POST"])
def predict():
    inputs_val = [int(i) for i in request.form.values()]

    predict_val = np.array(inputs_val).reshape(1,-1) #[1,2,3]

    predict_out = modelfl.predict(predict_val) #[[1,2,3]]

    output = round(predict_out[0], 2)

    return render_template('index.html', final_predict = f"Number of weekly riders : {output}")

if __name__ == "__main__":
    app.run(debug=True)