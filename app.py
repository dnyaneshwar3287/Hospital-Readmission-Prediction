from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("models/model.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    time_in_hospital = float(
        request.form["time_in_hospital"]
    )
    num_medications = float(
        request.form["num_medications"]
    )

    features_df = pd.DataFrame([{
        "age": age,
        "time_in_hospital": time_in_hospital,
        "num_medications": num_medications
    }])

    prediction = model.predict(features_df)

    if prediction[0] == 1:
        result = "High Risk of Readmission"
    else:
        result = "Low Risk of Readmission"

    return render_template(
        "index.html",
        prediction_text=result
    )


if __name__ == "__main__":
    app.run(debug=True)