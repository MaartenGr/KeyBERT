from types import SimpleNamespace

import pytest

pytest.importorskip("openai")

from keybert.llm import OpenAI  # noqa: E402


class Client:
    """Minimal stand-in for `openai.OpenAI` that records the request arguments."""

    def __init__(self):
        self.calls = []
        self.completions = SimpleNamespace(create=self._complete)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    def _complete(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(text="website, delivery")])

    def _chat(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content="website, delivery")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_openai_stop_sequence_is_not_shared():
    """The stop sequence of a completion model should not leak into other instances"""
    client = Client()
    completion_llm = OpenAI(client)
    chat_llm = OpenAI(client, chat=True)

    assert completion_llm.generator_kwargs == {"stop": "\n"}
    assert chat_llm.generator_kwargs == {}

    keywords = chat_llm.extract_keywords(["The website mentions that it only takes a couple of days to deliver."])
    assert keywords == [["website", "delivery"]]
    assert "stop" not in client.calls[-1]


def test_openai_generator_kwargs_are_not_modified():
    """The `generator_kwargs` passed by the user should be left untouched"""
    generator_kwargs = {"temperature": 0, "prompt": "ignored"}
    llm = OpenAI(Client(), generator_kwargs=generator_kwargs)

    assert generator_kwargs == {"temperature": 0, "prompt": "ignored"}
    assert llm.generator_kwargs == {"temperature": 0, "stop": "\n"}
