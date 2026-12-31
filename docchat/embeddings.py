"""Turns text into vectors, so that texts with similar meaning end up close to each other.

The model is multilingual: a question in Portuguese finds a passage written in English. It runs on
the server's CPU, which avoids the low request limits of the free embedding APIs.
"""

import numpy as np
import onnxruntime
from langchain_core.embeddings import Embeddings
from tokenizers import Padding, Tokenizer, Truncation

from docchat.model_files import get_model_folder

DIMENSIONS = 384
_MAX_TOKENS = 512
_BATCH_SIZE = 8


class LocalEmbeddings(Embeddings):
    def __init__(self) -> None:
        folder = get_model_folder()
        tokenizer = Tokenizer.from_file(folder / "tokenizer.json")
        tokenizer.truncation = Truncation(max_length=_MAX_TOKENS)
        tokenizer.padding = Padding(pad_id=1, pad_token="<pad>")
        self._tokenizer = tokenizer.compile()
        self._model = onnxruntime.InferenceSession(
            folder / "model.onnx", providers=["CPUExecutionProvider"]
        )

    # The model was trained with these two prefixes, and works poorly without them.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"passage: {text}" for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"query: {text}"])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = self._tokenizer.encode_batch(texts[start : start + _BATCH_SIZE])
            ids = np.array([encoding.ids for encoding in batch], dtype=np.int64)
            mask = np.array([encoding.attention_mask for encoding in batch], dtype=np.int64)
            [tokens] = self._model.run(
                ["last_hidden_state"],
                {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
            )
            # One vector per text: the average of its token vectors, ignoring the padding.
            weights = mask[:, :, None]
            vectors.extend(((tokens * weights).sum(axis=1) / weights.sum(axis=1)).tolist())
        return vectors
