import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

data = yf.download("AAPL",
                   start="2020-01-01",
                   end="2025-01-01")

close = data[['Close']]

scaler = MinMaxScaler()

scaled = scaler.fit_transform(close)

X=[]
y=[]

for i in range(60,len(scaled)):
    X.append(scaled[i-60:i,0])
    y.append(scaled[i,0])

X=np.array(X)
y=np.array(y)

X=np.reshape(X,
             (X.shape[0],
              X.shape[1],
              1))

model=Sequential()

model.add(LSTM(50,
               return_sequences=True,
               input_shape=(X.shape[1],1)))

model.add(LSTM(50))

model.add(Dense(1))

model.compile(optimizer='adam',
              loss='mse')

model.fit(X,y,
          epochs=5,
          batch_size=32)

pred=model.predict(X)

pred=scaler.inverse_transform(pred)

plt.figure(figsize=(10,5))

plt.plot(close[60:],
         label="Actual")

plt.plot(pred,
         label="Predicted")

plt.legend()

plt.title("Stock Price Prediction")

plt.show()