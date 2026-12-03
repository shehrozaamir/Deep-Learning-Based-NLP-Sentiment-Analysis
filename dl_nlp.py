import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Embedding, Dense, Dropout, LSTM, GRU, Bidirectional


df = pd.read_csv("IMDB Dataset.csv")
df = df.sample(4000, random_state=42).reset_index(drop=True)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

train_reviews = train_df["review"]
train_label   = train_df["sentiment"]

test_reviews  = test_df["review"]
test_label    = test_df["sentiment"]

# tokenizer sirf train par fit hota hai, test par nahi
tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(train_reviews)

train_seq = tokenizer.texts_to_sequences(train_reviews)
test_seq  = tokenizer.texts_to_sequences(test_reviews)

maxlen = 100
train_pad = pad_sequences(train_seq, maxlen=maxlen, padding="post", truncating="post")
test_pad  = pad_sequences(test_seq, maxlen=maxlen, padding="post", truncating="post")

label_map = {"negative": 0, "positive": 1}
train_y = train_label.map(label_map).to_numpy()
test_y  = test_label.map(label_map).to_numpy()

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)
print(df["sentiment"].value_counts())
print(df["sentiment"].value_counts(normalize=True) * 100)
max_words   = 10000
num_classes = 2

rnn_model = Sequential([
    Embedding(input_dim=max_words, output_dim=128, input_length=maxlen),
    SimpleRNN(units=128, return_sequences=True),
    Dropout(0.5),
    SimpleRNN(units=64),
    Dropout(0.5),
    Dense(units=num_classes, activation="softmax")
])

rnn_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

rnn_model.fit(
    train_pad,
    train_y,
    validation_data=(test_pad, test_y),
    epochs=5,
    batch_size=128,
    callbacks=[early_stopping]
)

rnn_loss, rnn_accuracy = rnn_model.evaluate(test_pad, test_y)
print(f"RNN Loss: {rnn_loss}")
print(f"RNN Accuracy: {rnn_accuracy}")

lstm_model = Sequential([
    Embedding(input_dim=max_words, output_dim=128, input_length=maxlen),
    LSTM(units=128, return_sequences=True),
    Dropout(0.5),
    LSTM(units=64),
    Dropout(0.5),
    Dense(units=num_classes, activation="softmax")
])

lstm_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

lstm_model.fit(
    train_pad,
    train_y,
    validation_data=(test_pad, test_y),
    epochs=5,
    batch_size=128,
    callbacks=[early_stopping]
)

lstm_loss, lstm_accuracy = lstm_model.evaluate(test_pad, test_y)
print(f"LSTM Loss: {lstm_loss}")
print(f"LSTM Accuracy: {lstm_accuracy}")

gru_model = Sequential([
    Embedding(input_dim=max_words, output_dim=128, input_length=maxlen),
    GRU(units=128, return_sequences=True),
    Dropout(0.5),
    GRU(units=64),
    Dropout(0.5),
    Dense(units=num_classes, activation="softmax")
])

gru_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

gru_model.fit(
    train_pad,
    train_y,
    validation_data=(test_pad, test_y),
    epochs=5,
    batch_size=128,
    callbacks=[early_stopping]
)

gru_loss, gru_accuracy = gru_model.evaluate(test_pad, test_y)
print(f"GRU Loss: {gru_loss}")
print(f"GRU Accuracy: {gru_accuracy}")

BiGRU = Sequential([
    Embedding(input_dim=max_words, output_dim=300, input_length=maxlen),
    Bidirectional(GRU(128, return_sequences=True)),
    Dropout(0.5),
    Bidirectional(GRU(64)),
    Dropout(0.5),
    Dense(num_classes, activation="softmax")
])

BiGRU.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

BiGRU.fit(
    train_pad,
    train_y,
    validation_data=(test_pad, test_y),
    epochs=5,
    batch_size=128,
    callbacks=[early_stopping]
)

BiGRU_loss, BiGRU_accuracy = BiGRU.evaluate(test_pad, test_y)
print(f"BiGRU Loss: {BiGRU_loss}")
print(f"BiGRU Accuracy: {BiGRU_accuracy}")

result_df = pd.DataFrame({
    "Model": ["RNN", "LSTM", "GRU", "BiGRU"],
    "Test Loss": [rnn_loss, lstm_loss, gru_loss, BiGRU_loss],
    "Test Accuracy": [rnn_accuracy, lstm_accuracy, gru_accuracy, BiGRU_accuracy]
}).sort_values(by="Test Accuracy", ascending=False)

print(result_df)




import os
import pickle

model_dir = 'Artifacts'
os.makedirs(model_dir, exist_ok=True)

# Save our LSTM Model
lstm_model.save(os.path.join(model_dir, 'LSTM_Model.keras'))

# Save the tokenizer
with open(os.path.join(model_dir, 'tokenizer.pkl'), 'wb') as file:
    pickle.dump(tokenizer, file)


