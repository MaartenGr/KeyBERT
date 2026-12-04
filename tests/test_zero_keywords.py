import pytest
from sklearn.feature_extraction.text import CountVectorizer

from keybert import KeyBERT
from keybert.backend import BaseEmbedder
from keybert.llm._base import BaseLLM


class WordCountEmbedder(BaseEmbedder):
    """Use deterministic word counts to exercise keyword ranking offline."""

    def embed(self, documents, verbose=False):
        """Embed documents using a small fixed vocabulary."""
        vectorizer = CountVectorizer(vocabulary=["apple", "pear", "plum"])
        return vectorizer.transform(documents).toarray()


@pytest.mark.parametrize("options", [{}, {"use_mmr": True}, {"use_maxsum": True}])
@pytest.mark.parametrize(
    "docs, expected",
    [("apple pear", []), (["apple pear"], []), (["apple pear", "pear"], [[], []]), ([], [])],
)
def test_zero_keywords(docs, expected, options):
    """Return an empty selection with the normal single or batch result shape."""
    model = KeyBERT(model=WordCountEmbedder())
    assert model.extract_keywords(docs, top_n=0, **options) == expected


def test_zero_keywords_with_llm(monkeypatch):
    """Skip the optional LLM when the caller requests no keywords."""

    def unexpected_llm_call(*args, **kwargs):
        pytest.fail("top_n=0 should not call the LLM")

    llm = BaseLLM()
    monkeypatch.setattr(llm, "extract_keywords", unexpected_llm_call)
    model = KeyBERT(model=WordCountEmbedder(), llm=llm)
    assert model.extract_keywords("apple pear", top_n=0) == [[]]
    assert model.extract_keywords(["apple", "pear"], top_n=0) == [[], []]
