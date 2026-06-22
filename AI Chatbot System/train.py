import nltk
import json
import random
import pickle
import numpy as np

from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD

nltk.download('punkt')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

intents = json.loads(open('intents.json').read())

words = []
classes = []
documents = []

for intent in intents['intents']:
    for pattern in intent['patterns']:
        word_list = nltk.word_tokenize(pattern)
        words.extend(word_list)

        documents.append((word_list, intent['tag']))

        if intent['tag'] not in classes:
            classes.append(intent['tag'])

words = sorted(set(words))
classes = sorted(set(classes))

pickle.dump(words, open('words.pkl','wb'))
pickle.dump(classes, open('classes.pkl','wb'))

training = []

for doc in documents:

    bag = []

    word_patterns = doc[0]

    for word in words:
        bag.append(1 if word in word_patterns else 0)

    output_row = [0] * len(classes)

    output_row[classes.index(doc[1])] = 1

    training.append([bag, output_row])

random.shuffle(training)

training = np.array(training, dtype=object)

train_x = list(training[:,0])
train_y = list(training[:,1])

model = Sequential()

model.add(Dense(8,input_shape=(len(train_x[0]),),activation='relu'))
model.add(Dense(8,activation='relu'))
model.add(Dense(len(train_y[0]),activation='softmax'))

model.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

model.fit(np.array(train_x),
          np.array(train_y),
          epochs=100,
          verbose=1)

model.save("chatbot_model.h5")

print("Model Trained")