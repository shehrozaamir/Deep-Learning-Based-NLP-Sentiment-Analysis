# Deep Learning Based NLP Sentiment Analysis

## Project Overview

This project focuses on performing sentiment analysis on IMDB movie reviews using Deep Learning and Natural Language Processing (NLP).

The objective is to classify movie reviews into two categories:
- Positive
- Negative

Four different recurrent neural network architectures were implemented and compared to evaluate their performance.

## Dataset

- **Dataset:** IMDB Movie Reviews Dataset
- **Original Dataset:** 50,000 reviews
- **Samples Used:** 4,000 reviews
- **Training Data:** 80% (3,200 reviews)
- **Testing Data:** 20% (800 reviews)
- **Sentiment Distribution:** Approximately 50.7% Positive and 49.3% Negative.

**Note:** Only 4,000 samples were selected because of limited computational resources (CPU and RAM).

## Technologies & Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras

## Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the IMDB dataset using Pandas.
2. Randomly selected 4,000 reviews.
3. Split the dataset into training and testing sets (80/20).
4. Applied Tokenization using Keras Tokenizer.
5. Fitted the tokenizer only on training reviews to prevent vocabulary leakage.
6. Converted text reviews into numerical sequences.
7. Applied padding and truncating to maintain a fixed sequence length of 100.
8. Encoded sentiment labels:
   - Negative = 0
   - Positive = 1

## Deep Learning Architectures

Four different architectures were implemented:

### 1. SimpleRNN
A basic recurrent neural network that processes sequential information and learns patterns from text data.

### 2. LSTM (Long Short-Term Memory)
Uses memory cells and gates to capture long-term dependencies in sequential data.

### 3. GRU (Gated Recurrent Unit)
A simplified recurrent architecture that uses gating mechanisms to learn sequential patterns.

### 4. Bidirectional GRU (BiGRU)
Processes sequences in both forward and backward directions to capture contextual information from both directions.

## Model Architecture

Each model uses:
- Embedding Layer
- Recurrent Layers
- Dropout (0.5) for reducing overfitting
- Dense Output Layer with Softmax activation

**Training Configuration:**
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Batch Size: 128
- Epochs: 5
- Early Stopping: Patience = 3
- Validation Monitoring: val_loss
- Maximum Sequence Length: 100

**Computational Limitation:**

Due to limited CPU processing power and RAM, only 4,000 reviews and 5 epochs were used. Training on a larger dataset would require more computational resources and time.

## Model Performance

The models were evaluated using test loss and test accuracy.

| Model | Test Loss | Test Accuracy |
|---|---:|---:|
| LSTM | 0.5145 | 74.75% |
| BiGRU | 0.5761 | 70.38% |
| GRU | 0.6905 | 51.65% |
| SimpleRNN | 0.7170 | 51.50% |

**Best Performing Model: LSTM**

LSTM achieved the highest test accuracy of 74.75% among the four implemented architectures.

## Strengths

- Implemented and compared four different recurrent architectures.
- Used an embedding layer for text representation.
- Applied Dropout to reduce overfitting.
- Used Early Stopping to monitor validation loss.
- Used a balanced subset of the IMDB dataset.
- Compared models using test loss and accuracy.

## Limitations

- Only 4,000 out of 50,000 reviews were used due to hardware limitations.
- Training was limited to 5 epochs.
- Model accuracy can potentially improve with more training data and further hyperparameter tuning.
- The models may struggle with short, ambiguous, or context-dependent sentences.
- The validation data was also used for final evaluation, so a separate validation and test split would provide a more reliable evaluation.

## Model Saving

The best-performing LSTM model and tokenizer were saved for future use.

```python
import os
import pickle

model_dir = "Artifacts"
os.makedirs(model_dir, exist_ok=True)

lstm_model.save(
    os.path.join(model_dir, "LSTM_Model.keras")
)

with open(
    os.path.join(model_dir, "tokenizer.pkl"), "wb"
) as file:
    pickle.dump(tokenizer, file)
```

## Future Improvements

- Train on a larger portion of the IMDB dataset.
- Experiment with more epochs and hyperparameter tuning.
- Use a separate validation dataset.
- Experiment with pretrained word embeddings.
- Explore Transformer-based architectures.
- Improve prediction performance on unseen reviews.

## Conclusion

This project provided practical experience with NLP preprocessing, word tokenization, sequence padding, and recurrent neural network architectures.

Among the four architectures, LSTM achieved the best performance with 74.75% test accuracy.

Despite limited computational resources, this project demonstrates the implementation and comparison of different Deep Learning approaches for text sentiment classification.
