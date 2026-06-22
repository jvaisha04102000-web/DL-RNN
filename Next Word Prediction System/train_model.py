import numpy as np
import pickle

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Load text
data = open(
    "dataset/text.txt",
    "r",
    encoding="utf-8"
).read()

# Tokenizer
tokenizer = Tokenizer()
tokenizer.fit_on_texts([data])

total_words = len(tokenizer.word_index) + 1

# Create sequences
input_sequences = []

for line in data.split('\n'):

    token_list = tokenizer.texts_to_sequences(
        [line]
    )[0]

    for i in range(
        1,
        len(token_list)
    ):
        ngram_seq = token_list[:i+1]
        input_sequences.append(
            ngram_seq
        )

# Padding
max_len = max(
    len(x)
    for x in input_sequences
)

input_sequences = np.array(
    pad_sequences(
        input_sequences,
        maxlen=max_len,
        padding='pre'
    )
)

X = input_sequences[:, :-1]
y = input_sequences[:, -1]

# One Hot
from tensorflow.keras.utils import to_categorical

y = to_categorical(
    y,
    num_classes=total_words
)

# Model
model = Sequential()

model.add(
    Embedding(
        total_words,
        64,
        input_length=max_len-1
    )
)

model.add(
    LSTM(100)
)

model.add(
    Dense(
        total_words,
        activation='softmax'
    )
)

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(
    X,
    y,
    epochs=200,
    verbose=1
)

model.save(
    "nextword_model.h5"
)

pickle.dump(
    tokenizer,
    open("tokenizer.pkl","wb")
)

pickle.dump(
    max_len,
    open("maxlen.pkl","wb")
)

print("Training Completed")