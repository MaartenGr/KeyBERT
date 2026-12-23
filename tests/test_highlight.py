import pytest
from sklearn.feature_extraction.text import CountVectorizer

from keybert._highlight import _highlight_n_gram


@pytest.mark.parametrize(
    "doc, keywords, ngram_range, expected",
    [
        # A keyword as long as the maximum n-gram must not drop the
        # word that follows it.
        (
            "alpha beta gamma delta",
            ["alpha beta"],
            (1, 2),
            "[black on #FFFF00]alpha beta[/] gamma delta",
        ),
        (
            "alpha beta gamma delta epsilon",
            ["alpha beta gamma"],
            (1, 3),
            "[black on #FFFF00]alpha beta gamma[/] delta epsilon",
        ),
        # A keyword shorter than the maximum n-gram must not duplicate
        # the words that follow it.
        (
            "alpha beta gamma delta epsilon",
            ["alpha"],
            (1, 3),
            "[black on #FFFF00]alpha[/] beta gamma delta epsilon",
        ),
        (
            "alpha beta gamma delta epsilon zeta",
            ["beta"],
            (1, 3),
            "alpha [black on #FFFF00]beta[/] gamma delta epsilon zeta",
        ),
        # Repeated and adjacent keywords keep every word exactly once.
        (
            "machine learning is fun and machine learning works",
            ["machine learning"],
            (1, 2),
            "[black on #FFFF00]machine learning[/] is fun and [black on #FFFF00]machine learning[/] works",
        ),
    ],
)
def test_highlight_n_gram_keeps_every_word(doc, keywords, ngram_range, expected):
    vectorizer = CountVectorizer(ngram_range=ngram_range).fit([doc])

    assert _highlight_n_gram(doc, keywords, vectorizer) == expected
