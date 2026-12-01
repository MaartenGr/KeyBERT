import numpy as np

from keybert import KeyBERT
from keybert.backend import BaseEmbedder


class SeedEmbedder(BaseEmbedder):
    def embed(self, documents, verbose=False):
        # Only seed terms need embedding when callers supply both embedding matrices.
        assert list(documents) == ["beta"]
        return np.array([[0.0, 1.0]])


def test_empty_seeds_leave_documents_unguided():
    model = KeyBERT(model=SeedEmbedder())
    docs = ["alpha beta", "alpha beta"]
    embeddings = {
        "doc_embeddings": np.array([[1.0, 0.8], [1.0, 0.8]]),
        "word_embeddings": np.eye(2),
    }

    unguided = model.extract_keywords(docs, **embeddings)
    guided = model.extract_keywords(docs, seed_keywords=["beta"], **embeddings)
    assert guided[0][0][0] == "beta"
    assert unguided[0][0][0] == "alpha"
    assert model.extract_keywords(docs, seed_keywords=[], **embeddings) == unguided
    assert model.extract_keywords(docs, seed_keywords=[[], ["beta"]], **embeddings) == [unguided[0], guided[1]]
