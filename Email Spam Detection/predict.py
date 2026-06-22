import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("spam_model.h5")

tokenizer = pickle.load(
    open("tokenizer.pkl","rb")
)

while True:

    msg = input("Enter Email Text: ")

    seq = tokenizer.texts_to_sequences([msg])

    padded = pad_sequences(
        seq,
        maxlen=50
    )

    pred = model.predict(padded)

    if pred[0][0] > 0.5:
        print("SPAM EMAIL")
    else:
        print("NOT SPAM")