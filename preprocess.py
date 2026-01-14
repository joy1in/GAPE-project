import re
import csv
import numpy as np
from collections import Counter
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from numpy.linalg import norm

corpus = """
Marine and Ocean Studies.A coastal survey records salinity, dissolved oxygen, and plankton density across sampling stations.Tidal patterns influence sediment transport and shoreline erosion during monsoon months.Fisheries management considers breeding seasons, catch limits, and habitat protection.Satellite imagery supports monitoring of algal blooms, oil spills, and sea surface temperature changes.
"""

corpus = corpus.lower()
corpus = re.sub(r'[^a-z\s]', '', corpus)

tokens = corpus.split()
vocab = sorted(set(tokens))

word_to_id = {word: idx for idx, word in enumerate(vocab)}
id_to_word = {idx: word for word, idx in word_to_id.items()}

word_frequency = Counter(tokens)

print("Tokens:", tokens)
print("Vocabulary Size:", len(vocab))
print("Word to ID:", word_to_id)
print("Word Frequency:", word_frequency)

# Fixed window size
W = 4

# Reuse tokens and word_to_id from preprocessing step
encoded_tokens = [word_to_id[word] for word in tokens]

# ---------- CBOW DATASET ----------
# Input: context words
# Output: target word
cbow_data = []

for i in range(len(encoded_tokens)):
    target = encoded_tokens[i]

    start = max(0, i - W)
    end = min(len(encoded_tokens), i + W + 1)

    context = [encoded_tokens[j] for j in range(start, end) if j != i]

    # Only keep samples with full context (optional but standard)
    if len(context) == 2 * W:
        cbow_data.append((context, target))

# Export CBOW dataset
with open("cbow_dataset.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["context_word_ids", "target_word_id"])
    for context, target in cbow_data:
        writer.writerow([context, target])


# ---------- SKIP-GRAM DATASET ----------
# Input: target word
# Output: each context word (pair-wise)
skipgram_data = []

for i in range(len(encoded_tokens)):
    target = encoded_tokens[i]

    start = max(0, i - W)
    end = min(len(encoded_tokens), i + W + 1)

    context = [encoded_tokens[j] for j in range(start, end) if j != i]

    for context_word in context:
        skipgram_data.append((target, context_word))

# Export Skip-gram dataset
with open("skipgram_dataset.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["target_word_id", "context_word_id"])
    for target, context_word in skipgram_data:
        writer.writerow([target, context_word])


print("CBOW and Skip-gram datasets generated and saved.")


# Vocabulary size
vocab_size = len(vocab)

# ---------- ONE-HOT ENCODING FUNCTION ----------
def one_hot_encode(word_id, vocab_size):
    vec = np.zeros(vocab_size, dtype=np.float32)
    vec[word_id] = 1.0
    return vec


# ---------- CBOW: ONE-HOT INPUTS & OUTPUTS ----------
# Input: average of context word one-hot vectors
# Output: target word one-hot vector

X_cbow = []
y_cbow = []

for context_ids, target_id in cbow_data:
    context_vectors = [one_hot_encode(cid, vocab_size) for cid in context_ids]
    
    # CBOW commonly uses the mean of context vectors
    context_mean = np.mean(context_vectors, axis=0)

    X_cbow.append(context_mean)
    y_cbow.append(one_hot_encode(target_id, vocab_size))

X_cbow = np.array(X_cbow)
y_cbow = np.array(y_cbow)


# ---------- SKIP-GRAM: ONE-HOT INPUTS & OUTPUTS ----------
# Input: target word one-hot vector
# Output: context word one-hot vector

X_skipgram = []
y_skipgram = []

for target_id, context_id in skipgram_data:
    X_skipgram.append(one_hot_encode(target_id, vocab_size))
    y_skipgram.append(one_hot_encode(context_id, vocab_size))

X_skipgram = np.array(X_skipgram)
y_skipgram = np.array(y_skipgram)


# ---------- SHAPE CHECK ----------
print("CBOW Input Shape:", X_cbow.shape)
print("CBOW Output Shape:", y_cbow.shape)

print("Skip-gram Input Shape:", X_skipgram.shape)
print("Skip-gram Output Shape:", y_skipgram.shape)

# ================================
# KERAS CBOW & SKIP-GRAM MODELS
# One-hot input → 10D embedding → softmax output
# ================================


# -------------------------------
# CONFIGURATION
# -------------------------------
EMBEDDING_DIM = 10
EPOCHS = 50              # configurable number of epochs (E)
LEARNING_RATES = [0.01, 0.005, 0.001]

vocab_size = len(vocab)

# -------------------------------
# CBOW MODEL
# -------------------------------

def build_cbow_model(vocab_size, embedding_dim, learning_rate):
    inputs = Input(shape=(vocab_size,))
    
    # Hidden layer = embedding layer (linear)
    embedding = Dense(
        embedding_dim,
        use_bias=False,
        name="cbow_embedding"
    )(inputs)
    
    outputs = Dense(
        vocab_size,
        activation="softmax"
    )(embedding)
    
    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy"
    )
    return model


# -------------------------------
# SKIP-GRAM MODEL
# -------------------------------
def build_skipgram_model(vocab_size, embedding_dim, learning_rate):
    inputs = Input(shape=(vocab_size,))
    
    embedding = Dense(
        embedding_dim,
        use_bias=False,
        name="skipgram_embedding"
    )(inputs)
    
    outputs = Dense(
        vocab_size,
        activation="softmax"
    )(embedding)
    
    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy"
    )
    return model


# -------------------------------
# TRAINING + LOSS LOGGING
# -------------------------------
def train_and_log(model, X, y, epochs, loss_file):
    losses = []
    for epoch in range(epochs):
        history = model.fit(
            X, y,
            epochs=1,
            batch_size=32,
            shuffle=True,
            verbose=0
        )
        loss = history.history["loss"][0]
        losses.append(loss)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.6f}")
    
    with open(loss_file, "w") as f:
        for l in losses:
            f.write(f"{l}\n")
    
    return losses


# -------------------------------
# LEARNING RATE EXPERIMENTS
# -------------------------------

for lr in LEARNING_RATES:
    print(f"\n===== CBOW | Learning Rate = {lr} =====")
    cbow_model = build_cbow_model(vocab_size, EMBEDDING_DIM, lr)
    train_and_log(
        cbow_model,
        X_cbow,
        y_cbow,
        EPOCHS,
        f"loss_cbow_lr_{lr}.txt"
    )

    print(f"\n===== SKIP-GRAM | Learning Rate = {lr} =====")
    skipgram_model = build_skipgram_model(vocab_size, EMBEDDING_DIM, lr)
    train_and_log(
        skipgram_model,
        X_skipgram,
        y_skipgram,
        EPOCHS,
        f"loss_skipgram_lr_{lr}.txt"
    )


# -------------------------------
# SAVE FINAL LOSS FILES (DEFAULT)
# -------------------------------
# (Using the middle learning rate as reference)
DEFAULT_LR = LEARNING_RATES[1]

cbow_model = build_cbow_model(vocab_size, EMBEDDING_DIM, DEFAULT_LR)
loss_cbow = train_and_log(
    cbow_model,
    X_cbow,
    y_cbow,
    EPOCHS,
    "loss_cbow.txt"
)

skipgram_model = build_skipgram_model(vocab_size, EMBEDDING_DIM, DEFAULT_LR)
loss_skipgram = train_and_log(
    skipgram_model,
    X_skipgram,
    y_skipgram,
    EPOCHS,
    "loss_skipgram.txt"
)


# -------------------------------
# EXTRACT LEARNED EMBEDDINGS
# -------------------------------
cbow_embeddings = cbow_model.get_layer("cbow_embedding").get_weights()[0]
skipgram_embeddings = skipgram_model.get_layer("skipgram_embedding").get_weights()[0]

print("\nCBOW Embedding Matrix Shape:", cbow_embeddings.shape)
print("Skip-gram Embedding Matrix Shape:", skipgram_embeddings.shape)
cbow_embeddings = cbow_model.get_layer("cbow_embedding").get_weights()[0]

with open("embeddings_cbow.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["word"] + [f"dim_{i}" for i in range(EMBEDDING_DIM)])
    for idx, word in id_to_word.items():
        writer.writerow([word] + cbow_embeddings[idx].tolist())

skipgram_embeddings = skipgram_model.get_layer("skipgram_embedding").get_weights()[0]

with open("embeddings_skipgram.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["word"] + [f"dim_{i}" for i in range(EMBEDDING_DIM)])
    for idx, word in id_to_word.items():
        writer.writerow([word] + skipgram_embeddings[idx].tolist())

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (norm(vec1) * norm(vec2))

query_words = [
    "marine",        # ocean studies
    "salinity",      # chemistry
    "fisheries",     # management
    "satellite",     # remote sensing
    "temperature"   # climate
]

embedding_matrix = cbow_embeddings      # or skipgram_embeddings
model_name = "CBOW"                     # or "Skip-gram"

with open("similarity_results.txt", "w", encoding="utf-8") as f:
    f.write(f"Cosine Similarity Results ({model_name})\n")

    for query in query_words:
        if query not in word_to_id:
            continue

        q_id = word_to_id[query]
        q_vec = embedding_matrix[q_id]

        similarities = []
        for i in range(len(vocab)):
            if i != q_id:
                sim = cosine_similarity(q_vec, embedding_matrix[i])
                similarities.append((id_to_word[i], sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        top5 = similarities[:5]

        f.write(f"\nQuery word: {query}\n")
        for word, score in top5:
            f.write(f"{word}\t{score:.4f}\n")
