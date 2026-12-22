import pytest

from keybert.llm._utils import process_candidate_keywords


@pytest.mark.parametrize(
    "candidates, expected",
    [
        ([[], ["orchard"]], [[], ["orchard"]]),
        ([[], [("orchard", 0.8)]], [[], ["orchard"]]),
        ([[("apple", 0.7)], []], [["apple"], []]),
        ([[], []], [[], []]),
        ([], [[], []]),
        (None, [None, None]),
    ],
)
def test_candidate_keywords_keep_one_row_per_document(candidates, expected):
    assert process_candidate_keywords(["the and", "orchard"], candidates) == expected


def test_single_document_scored_keywords():
    assert process_candidate_keywords(["orchard"], [("orchard", 0.8)]) == [["orchard"]]
