import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Load dataset
df = pd.read_csv("dataset/spam.csv", encoding="latin-1")

df = df[['v1','v2']]
df.columns = ['label','text']

# Convert labels
df['label'] = df['label'].map({'ham':0,'spam':1})

texts = df['text']
labels = df['label']

# Tokenization
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X = pad_sequences(sequences, maxlen=50)
y = labels.values

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# LSTM Model
model = Sequential([
    Embedding(5000, 64, input_length=50),
    LSTM(64),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)

loss, acc = model.evaluate(X_test, y_test)

print(f"Accuracy: {acc*100:.2f}%")

model.save("spam_model.h5")

import pickle
pickle.dump(tokenizer, open("tokenizer.pkl","wb"))

print("Model Saved Successfully")