from flask import Flask, render_template, request
import random

app = Flask(__name__)

responses = {
    "hi":"Hello!",
    "hello":"Hi there!",
    "bye":"Goodbye!",
    "thanks":"You're welcome!"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get")
def chatbot():

    msg = request.args.get("msg").lower()

    return responses.get(msg,
                         "I don't understand")

if __name__ == "__main__":
    app.run(debug=True)