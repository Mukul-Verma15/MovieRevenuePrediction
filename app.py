from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("movie_revenue_model.pkl")

sample = pd.DataFrame({
    "title": ["Breaking Bad"],
    "year": [2008],
    "imdb_id": ["tt0903747"],
    "tmdb_id": [1396],
    "trakt_id": [1388]
})

prediction = model.predict(sample)

print(prediction)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    title = request.form["title"]
    year = int(request.form["year"])
    imdb_id = request.form["imdb_id"]
    tmdb_id = int(request.form["tmdb_id"])
    trakt_id = int(request.form["trakt_id"])

    sample = pd.DataFrame({
        "title":[title],
        "year":[year],
        "imdb_id":[imdb_id],
        "tmdb_id":[tmdb_id],
        "trakt_id":[trakt_id]
    })

    prediction = model.predict(sample)[0]

    return render_template(
        "index.html",
        prediction=round(prediction,2)
    )


if __name__ == "__main__":
    app.run(debug=True)