import numpy as np
import pytest

from keybert import KeyBERT
from keybert.backend._base import BaseEmbedder


class FakeEmbedder(BaseEmbedder):
    def embed(self, documents, verbose=False):
        return np.random.default_rng(0).random((len(documents), 8))


@pytest.fixture()
def model():
    return KeyBERT(model=FakeEmbedder())


DOC = "the cat sat on the mat and the dog ran in the park"


@pytest.mark.parametrize("seed_keywords", [[], [[]], [["cat"], []]])
def test_empty_seed_keywords_raise(model, seed_keywords):
    with pytest.raises(ValueError, match="seed_keywords"):
        model.extract_keywords(DOC, seed_keywords=seed_keywords)


@pytest.mark.parametrize("diversity", [-0.1, 1.1, float("nan"), float("inf")])
def test_out_of_range_diversity_raises(model, diversity):
    with pytest.raises(ValueError, match="diversity"):
        model.extract_keywords(DOC, use_mmr=True, diversity=diversity)


def test_valid_seed_keywords_and_diversity(model):
    keywords = model.extract_keywords(DOC, top_n=3, seed_keywords=["cat"], use_mmr=True, diversity=0.5)
    assert len(keywords) == 3
