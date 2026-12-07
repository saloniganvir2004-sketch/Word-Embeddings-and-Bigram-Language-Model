import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    """Normalize text and tokenize words and punctuation."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[.!?,;:]", text.lower())


def build_vocabulary(tokens: list[str], min_frequency: int = 1):
    """Build deterministic token-to-index and index-to-token mappings."""
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1.")

    counts = Counter(tokens)
    vocabulary = sorted(
        token for token, count in counts.items()
        if count >= min_frequency
    )
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    id_to_token = {index: token for token, index in token_to_id.items()}
    return token_to_id, id_to_token, counts
