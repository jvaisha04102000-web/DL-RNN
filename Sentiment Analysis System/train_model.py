import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Load Dataset
df = pd.read_csv("dataset/IMDB Dataset.csv")

texts = df["review"]
labels = df["sentiment"]

labels = labels.map({
    "positive":1,
    "negative":0
})

# Tokenization
tokenizer = Tokenizer(num_words=5000)

tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X = pad_sequences(
    sequences,
    maxlen=100
)

y = labels.values

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = Sequential([
    Embedding(5000,64,input_length=100),
    LSTM(64),
    Dense(1,activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=3,
    batch_size=64,
    validation_data=(X_test,y_test)
)

loss, acc = model.evaluate(
    X_test,
    y_test
)

print("Accuracy:",acc)

model.save("sentiment_model.h5")

pickle.dump(
    tokenizer,
    open("tokenizer.pkl","wb")
)

print("Model Saved")