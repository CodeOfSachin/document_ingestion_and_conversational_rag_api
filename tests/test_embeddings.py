from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services import embeddings


def test_embeddings_batch_inputs_and_preserve_response_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = MagicMock()
    client.__enter__.return_value = client
    client.embeddings.create.side_effect = [
        SimpleNamespace(
            data=[
                SimpleNamespace(index=i, embedding=[float(i)])
                for i in reversed(range(64))
            ]
        ),
        SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[64.0])]),
    ]
    monkeypatch.setattr(embeddings, "OpenAI", lambda: client)
    texts = [f"chunk {index}" for index in range(65)]
    assert embeddings.embed_texts(texts) == [[float(index)] for index in range(65)]
    calls = client.embeddings.create.call_args_list
    assert calls[0].kwargs["input"] == texts[:64]
    assert calls[1].kwargs["input"] == texts[64:]


def test_empty_input_does_not_call_embedding_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = MagicMock()
    monkeypatch.setattr(embeddings, "OpenAI", client)
    assert embeddings.embed_texts([]) == []
    client.assert_not_called()
