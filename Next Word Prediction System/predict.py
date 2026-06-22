import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model(
    "nextword_model.h5"
)

tokenizer = pickle.load(
    open("tokenizer.pkl","rb")
)

max_len = pickle.load(
    open("maxlen.pkl","rb")
)

while True:

    text = input(
        "\nEnter Text: "
    )

    seq = tokenizer.texts_to_sequences(
        [text]
    )[0]

    seq = pad_sequences(
        [seq],
        maxlen=max_len-1,
        padding='pre'
    )

    pred = np.argmax(
        model.predict(
            seq,
            verbose=0
        ),
        axis=-1
    )[0]

    output_word = ""

    for word, index in tokenizer.word_index.items():

        if index == pred:
            output_word = word
            break

    print(
        "Predicted Next Word:",
        output_word
    )