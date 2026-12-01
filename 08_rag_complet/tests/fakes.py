"""Faux client Mistral pour tester la logique sans réseau ni clé API."""

import hashlib
import re
from types import SimpleNamespace

import numpy as np

DIM = 512


def _fake_embedding(text):
    # "sac de mots" haché : deux textes qui partagent des mots ont des vecteurs proches.
    # Ça suffit largement pour vérifier que la recherche renvoie le bon chunk.
    vec = np.zeros(DIM, dtype="float32")
    for word in re.findall(r"\w+", text.lower()):
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    return vec.tolist()


class FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def create(self, model, inputs):
        self.calls += 1
        return SimpleNamespace(data=[SimpleNamespace(embedding=_fake_embedding(t)) for t in inputs])


class FakeChat:
    def __init__(self, answer="RAG : question sur la commune"):
        self.answer = answer
        self.last_messages = None

    def complete(self, model, messages, **kwargs):
        self.last_messages = messages
        message = SimpleNamespace(content=self.answer)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeMistral:
    def __init__(self, chat_answer="RAG : question sur la commune"):
        self.embeddings = FakeEmbeddings()
        self.chat = FakeChat(chat_answer)
