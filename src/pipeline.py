from src.preprocessing import tokenize, build_vocabulary
from src.bigram import BigramLanguageModel
from src.skipgram import SkipGramNS


def split_sentences(text):
    import re
    raw_sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [tokenize(sentence) for sentence in raw_sentences if tokenize(sentence)]


def build_training_pairs(tokens, token_to_id, window_size=2):
    pairs = []
    ids = [token_to_id[token] for token in tokens if token in token_to_id]

    for index, center in enumerate(ids):
        start = max(0, index - window_size)
        end = min(len(ids), index + window_size + 1)

        for context_index in range(start, end):
            if context_index != index:
                pairs.append((center, ids[context_index]))

    return pairs


def train_language_system(
    text,
    embedding_dim=32,
    window_size=2,
    epochs=100,
    learning_rate=0.025,
    test_size=0.2,
    seed=42
):
    sentences = split_sentences(text)

    if len(sentences) < 3:
        raise ValueError("Provide at least three sentences for train/test evaluation.")

    import numpy as np
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(sentences))

    test_count = max(1, int(round(len(sentences) * test_size)))
    test_count = min(test_count, len(sentences) - 2)

    test_indices = set(indices[:test_count])
    train_sentences = [
        sentence for i, sentence in enumerate(sentences)
        if i not in test_indices
    ]
    test_sentences = [
        sentence for i, sentence in enumerate(sentences)
        if i in test_indices
    ]

    train_tokens = [token for sentence in train_sentences for token in sentence]
    test_tokens = [token for sentence in test_sentences for token in sentence]

    token_to_id, id_to_token, counts = build_vocabulary(train_tokens)

    if len(token_to_id) < 2:
        raise ValueError("Training data must contain at least two unique tokens.")

    pairs = []
    for sentence in train_sentences:
        pairs.extend(build_training_pairs(sentence, token_to_id, window_size))

    if not pairs:
        raise ValueError("Not enough training tokens to create Skip-Gram pairs.")

    model = SkipGramNS(len(token_to_id), embedding_dim=embedding_dim, seed=seed)
    model.train(
        pairs,
        epochs=epochs,
        learning_rate=learning_rate
    )

    bigram = BigramLanguageModel(alpha=1.0).fit(train_sentences)
    test_perplexity = bigram.perplexity(test_sentences)

    return {
        "tokens": train_tokens,
        "test_tokens": test_tokens,
        "train_sentences": train_sentences,
        "test_sentences": test_sentences,
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
        "counts": counts,
        "pairs": pairs,
        "skipgram": model,
        "bigram": bigram,
        "test_perplexity": test_perplexity,
        "train_sentence_count": len(train_sentences),
        "test_sentence_count": len(test_sentences),
    }
