import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model(
    "sentiment_model.h5"
)

tokenizer = pickle.load(
    open("tokenizer.pkl","rb")
)

while True:

    review = input(
        "Enter Review: "
    )

    seq = tokenizer.texts_to_sequences(
        [review]
    )

    padded = pad_sequences(
        seq,
        maxlen=100
    )

    pred = model.predict(
        padded,
        verbose=0
    )

    if pred[0][0] > 0.5:
        print("Positive Review")
    else:
        print("Negative Review")