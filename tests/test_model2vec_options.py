import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest



@pytest.mark.parametrize("shared", [False, True])
def test_distillation_uses_each_corpus(monkeypatch, shared):
    pytest.importorskip("model2vec")
    from keybert.backend._model2vec import Model2VecBackend

    distill = Mock()
    monkeypatch.setitem(sys.modules, "model2vec.distill", SimpleNamespace(distill=distill))
    options = {"distill_kwargs": {"pca_dims": 32}} if shared else {}

    for word in ("orchard", "galaxy"):
        backend = Model2VecBackend("encoder", distill=True, **options)
        backend.embed([word])
        assert distill.call_args.kwargs["vocabulary"] == [word]

    if shared:
        assert options["distill_kwargs"] == {"pca_dims": 32}
