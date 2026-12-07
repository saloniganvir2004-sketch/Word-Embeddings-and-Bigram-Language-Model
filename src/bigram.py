from collections import Counter, defaultdict
import math


class BigramLanguageModel:
    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.unigrams = Counter()
        self.bigrams = defaultdict(Counter)
        self.vocabulary = set()

    def fit(self, sentences):
        self.unigrams.clear()
        self.bigrams.clear()
        self.vocabulary.clear()

        for sentence in sentences:
            tokens = ["<s>"] + list(sentence) + ["</s>"]
            self.unigrams.update(tokens)
            self.vocabulary.update(tokens)

            for first, second in zip(tokens, tokens[1:]):
                self.bigrams[first][second] += 1

        return self

    def predict_next(self, word, top_k=5):
        if top_k < 1:
            raise ValueError("top_k must be positive")

        vocab = sorted(self.vocabulary)
        denominator = self.unigrams[word] + self.alpha * len(vocab)

        scores = {
            token: (
                self.bigrams[word][token] + self.alpha
            ) / denominator
            for token in vocab
        }

        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

    def sentence_probability(self, sentence):
        tokens = ["<s>"] + list(sentence) + ["</s>"]
        vocab_size = max(len(self.vocabulary), 1)
        log_probability = 0.0

        for first, second in zip(tokens, tokens[1:]):
            denominator = self.unigrams[first] + self.alpha * vocab_size
            probability = (
                self.bigrams[first][second] + self.alpha
            ) / denominator
            log_probability += math.log(probability)

        return math.exp(log_probability)

    def perplexity(self, sentences):
        total_log_probability = 0.0
        total_tokens = 0
        vocab_size = max(len(self.vocabulary), 1)

        for sentence in sentences:
            tokens = ["<s>"] + list(sentence) + ["</s>"]
            for first, second in zip(tokens, tokens[1:]):
                denominator = self.unigrams[first] + self.alpha * vocab_size
                probability = (
                    self.bigrams[first][second] + self.alpha
                ) / denominator
                total_log_probability += math.log(probability)
                total_tokens += 1

        return math.exp(-total_log_probability / max(total_tokens, 1))
