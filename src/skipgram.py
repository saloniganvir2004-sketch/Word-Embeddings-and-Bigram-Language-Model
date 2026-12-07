import numpy as np


class SkipGramNS:
    """Skip-Gram Word2Vec with Negative Sampling."""

    def __init__(self, vocab_size, embedding_dim=64, seed=42):
        if vocab_size < 2 or embedding_dim < 1:
            raise ValueError("Invalid vocabulary or embedding dimension.")

        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.input_embeddings = rng.normal(
            0, 0.1, (vocab_size, embedding_dim)
        )
        self.output_embeddings = np.zeros((vocab_size, embedding_dim))
        self.loss_history = []

    def train(self, pairs, epochs=100, learning_rate=0.025,
              negative_samples=5, seed=42):
        rng = np.random.default_rng(seed)
        pairs = np.asarray(pairs, dtype=np.int64)

        if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0:
            raise ValueError("pairs must be a non-empty (n, 2) array.")

        for _ in range(epochs):
            total_loss = 0.0
            rng.shuffle(pairs)

            for center, context in pairs:
                negatives = rng.integers(
                    0, self.vocab_size, size=negative_samples
                )

                center_vector = self.input_embeddings[center].copy()

                positive_score = np.clip(
                    np.dot(center_vector, self.output_embeddings[context]),
                    -15, 15
                )
                positive_prob = 1 / (1 + np.exp(-positive_score))
                total_loss -= np.log(positive_prob + 1e-10)

                center_gradient = (positive_prob - 1) * self.output_embeddings[context]
                self.output_embeddings[context] -= (
                    learning_rate * (positive_prob - 1) * center_vector
                )

                for negative in negatives:
                    negative_score = np.clip(
                        np.dot(center_vector, self.output_embeddings[negative]),
                        -15, 15
                    )
                    negative_prob = 1 / (1 + np.exp(-negative_score))
                    total_loss -= np.log(1 - negative_prob + 1e-10)

                    center_gradient += negative_prob * self.output_embeddings[negative]
                    self.output_embeddings[negative] -= (
                        learning_rate * negative_prob * center_vector
                    )

                self.input_embeddings[center] -= learning_rate * center_gradient

            self.loss_history.append(total_loss / len(pairs))

        return self

    @property
    def embeddings(self):
        return self.input_embeddings.copy()

    def most_similar(self, word_id, top_k=5):
        if not 0 <= word_id < self.vocab_size:
            raise ValueError("word_id is outside the vocabulary.")
        if top_k < 1:
            raise ValueError("top_k must be positive.")

        vectors = self.input_embeddings
        norms = np.linalg.norm(vectors, axis=1)
        similarities = vectors @ vectors[word_id]
        similarities /= np.maximum(norms * norms[word_id], 1e-12)
        similarities[word_id] = -np.inf

        indices = np.argsort(similarities)[::-1][:top_k]
        return [(int(i), float(similarities[i])) for i in indices]
