import pickle
from flask import Flask,request,jsonify,render_template
import numpy as np
import pandas as pd

application = Flask(__name__)
app=application

app.config['DEBUG'] = True

model = pickle.load(open('Models/MultipleLinearRegression.pkl','rb'))
scaler= pickle.load(open('Models/Scaler.pkl','rb'))

@app.route("/")
def helloworld():
    return render_template('index.html')

@app.route("/predictdata",methods=['GET','POST'])
def predict_datapoints():
    if request.method=='POST':
    
        Open = float(request.form.get('Open'))
        High = float(request.form.get('High'))
        Low = float(request.form.get('Low'))
        Close = float(request.form.get('Close'))
        Volume = float(request.form.get('Volume'))
        
        new_data_scaled = scaler.transform([[Open, High, Low, Close, Volume]])
        result = model.predict(new_data_scaled)

        return render_template('home.html', results=result[0])

    else:
        return render_template('home.html')


if __name__ == "__main__":
    app.run(host="0.0.0.0")