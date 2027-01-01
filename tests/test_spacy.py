from types import SimpleNamespace

import numpy as np

from keybert.backend._spacy import SpacyBackend


class DummySpacyModel:
    __module__ = "spacy.language"
    component_names = ["transformer"]

    def __init__(self, outputs):
        self.outputs = outputs

    def __call__(self, text):
        return SimpleNamespace(_=SimpleNamespace(trf_data=self.outputs[text]))


def curated_output(pieces):
    return SimpleNamespace(last_hidden_layer_state=SimpleNamespace(data=np.array(pieces)))


def test_curated_transformer_pools_wordpieces_per_document():
    model = DummySpacyModel({"first": curated_output([[1, 2], [3, 6]]), "second": curated_output([[0, 1]])})

    embeddings = SpacyBackend(model).embed(["first", "second"])

    np.testing.assert_allclose(embeddings, [[2, 4], [0, 1]])


def test_empty_curated_output_uses_fallback_document():
    model = DummySpacyModel({"": curated_output(np.empty((0, 0))), "An empty document": curated_output([[3, 5]])})

    np.testing.assert_allclose(SpacyBackend(model).embed([""]), [[3, 5]])


def test_legacy_transformer_uses_pooled_tensor():
    output = SimpleNamespace(tensors=(np.zeros((1, 3, 2)), np.array([[1, 2]])))
    model = DummySpacyModel({"text": output})

    np.testing.assert_allclose(SpacyBackend(model).embed(["text"]), [[1, 2]])
