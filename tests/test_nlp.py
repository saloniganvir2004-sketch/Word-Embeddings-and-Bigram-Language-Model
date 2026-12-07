import numpy as np
import pytest

from src.preprocessing import tokenize, build_vocabulary
from src.bigram import BigramLanguageModel
from src.skipgram import SkipGramNS
from src.pipeline import train_language_system, build_training_pairs


def test_tokenization():
    assert tokenize("Hello World!") == ["hello", "world", "!"]


def test_vocabulary():
    mapping, reverse, counts = build_vocabulary(["ai", "ml", "ai"])
    assert reverse[mapping["ai"]] == "ai"
    assert counts["ai"] == 2


def test_bigram_training_and_prediction():
    model = BigramLanguageModel(alpha=1.0)
    model.fit([["machine", "learning"], ["machine", "vision"]])
    predictions = model.predict_next("machine", top_k=2)
    assert len(predictions) == 2
    assert all(0 <= probability <= 1 for _, probability in predictions)


def test_bigram_perplexity():
    model = BigramLanguageModel().fit([["natural", "language"]])
    assert np.isfinite(model.perplexity([["natural", "language"]]))


def test_skipgram_training():
    model = SkipGramNS(vocab_size=4, embedding_dim=8, seed=42)
    model.train([(0, 1), (1, 2), (2, 3)], epochs=5)
    assert len(model.loss_history) == 5
    assert model.embeddings.shape == (4, 8)


def test_similarity():
    model = SkipGramNS(vocab_size=5, embedding_dim=8)
    results = model.most_similar(0, top_k=3)
    assert len(results) == 3
    assert all(index != 0 for index, _ in results)


def test_training_pipeline():
    result = train_language_system(
        "artificial intelligence learns patterns. "
        "machine learning discovers patterns. deep learning identifies complex features.",
        embedding_dim=8,
        epochs=5
    )
    assert len(result["token_to_id"]) > 1
    assert len(result["skipgram"].loss_history) == 5
    assert result["bigram"] is not None


def test_training_pairs():
    vocabulary = {"a": 0, "b": 1, "c": 2}
    pairs = build_training_pairs(["a", "b", "c"], vocabulary, 1)
    assert len(pairs) == 4


def test_invalid_bigram_alpha():
    with pytest.raises(ValueError):
        BigramLanguageModel(alpha=0)


def test_invalid_skipgram_vocabulary():
    with pytest.raises(ValueError):
        SkipGramNS(vocab_size=1)
