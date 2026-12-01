"""
Gestion du vector store : découpage en chunks, embeddings Mistral, index FAISS,
sauvegarde sur disque et recherche des passages les plus proches d'une question.
"""

import logging
import os
import pickle
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENT_CHUNKS_FILE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    FAISS_INDEX_FILE,
    MISTRAL_API_KEY,
)

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Crée, charge et interroge l'index FAISS du projet."""

    def __init__(self, client=None):
        self.index: Optional[faiss.Index] = None
        self.document_chunks: List[Dict[str, Any]] = []

        # le client peut être injecté (pratique pour les tests sans appeler l'API)
        if client is None and MISTRAL_API_KEY:
            from mistralai.client import Mistral

            client = Mistral(api_key=MISTRAL_API_KEY)
        self.mistral_client = client

        self._load_index_and_chunks()

    def _load_index_and_chunks(self):
        if not (os.path.exists(FAISS_INDEX_FILE) and os.path.exists(DOCUMENT_CHUNKS_FILE)):
            logger.warning("Pas d'index FAISS sur le disque pour l'instant, lancer indexer.py.")
            return
        try:
            self.index = faiss.read_index(FAISS_INDEX_FILE)
            with open(DOCUMENT_CHUNKS_FILE, "rb") as f:
                self.document_chunks = pickle.load(f)
            logger.info(f"Index chargé : {self.index.ntotal} vecteurs, {len(self.document_chunks)} chunks.")
        except Exception as e:
            logger.error(f"Erreur au chargement de l'index ou des chunks : {e}")
            self.index = None
            self.document_chunks = []

    def _split_documents_to_chunks(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,     # on mesure en caractères, pas en tokens
            add_start_index=True,    # position du chunk dans le document d'origine
        )

        all_chunks = []
        for doc_index, doc in enumerate(documents):
            pieces = text_splitter.create_documents([doc["page_content"]], metadatas=[doc["metadata"]])
            logger.info(f"{doc['metadata'].get('filename', '?')} : {len(pieces)} chunks")

            for i, piece in enumerate(pieces):
                all_chunks.append({
                    "id": f"{doc_index}_{i}",
                    "text": piece.page_content,
                    "metadata": {
                        **piece.metadata,  # source, category... hérités du document
                        "chunk_id_in_doc": i,
                    },
                })

        logger.info(f"{len(all_chunks)} chunks créés au total.")
        return all_chunks

    def _embed(self, texts: List[str]) -> np.ndarray:
        response = self.mistral_client.embeddings.create(model=EMBEDDING_MODEL, inputs=texts)
        return np.array([item.embedding for item in response.data], dtype="float32")

    def _generate_embeddings(self, chunks: List[Dict[str, Any]]) -> Optional[np.ndarray]:
        if self.mistral_client is None:
            logger.error("Impossible de générer les embeddings : MISTRAL_API_KEY manquante.")
            return None

        batches = []
        total = (len(chunks) + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE
        for b, start in enumerate(range(0, len(chunks), EMBEDDING_BATCH_SIZE), start=1):
            texts = [c["text"] for c in chunks[start:start + EMBEDDING_BATCH_SIZE]]
            logger.info(f"Lot {b}/{total} ({len(texts)} chunks)")
            try:
                batches.append(self._embed(texts))
            except Exception as e:
                # La version de la formation remplaçait un lot raté par des vecteurs nuls.
                # Je préfère arrêter : un index avec des trous donne des résultats faux
                # sans que personne ne s'en rende compte.
                logger.error(f"Échec de l'API d'embedding sur le lot {b} : {e}")
                return None

        embeddings = np.vstack(batches)
        logger.info(f"Embeddings générés : {embeddings.shape}")
        return embeddings

    def build_index(self, documents: List[Dict[str, Any]]):
        """Découpe les documents, calcule les embeddings, crée l'index et le sauvegarde."""
        if not documents:
            logger.warning("Aucun document fourni, rien à indexer.")
            return

        chunks = self._split_documents_to_chunks(documents)
        if not chunks:
            logger.error("Le découpage n'a produit aucun chunk.")
            return

        embeddings = self._generate_embeddings(chunks)
        if embeddings is None or embeddings.shape[0] != len(chunks):
            logger.error("Index non construit : embeddings manquants ou incomplets.")
            return

        # Similarité cosinus avec FAISS : on normalise les vecteurs (norme = 1), et le
        # produit scalaire (IndexFlatIP) devient alors exactement le cosinus.
        # Plus intuitif qu'une distance L2 : le score est entre -1 et 1, plus c'est haut mieux c'est.
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        self.index = index
        self.document_chunks = chunks
        logger.info(f"Index FAISS créé avec {index.ntotal} vecteurs.")
        self._save_index_and_chunks()

    def _save_index_and_chunks(self):
        os.makedirs(os.path.dirname(FAISS_INDEX_FILE), exist_ok=True)
        try:
            faiss.write_index(self.index, FAISS_INDEX_FILE)
            # FAISS ne garde que les vecteurs, les textes et métadonnées vont dans un pickle,
            # dans le même ordre que l'index
            with open(DOCUMENT_CHUNKS_FILE, "wb") as f:
                pickle.dump(self.document_chunks, f)
            logger.info("Index et chunks sauvegardés.")
        except Exception as e:
            logger.error(f"Erreur pendant la sauvegarde : {e}")

    def search(self, query_text: str, k: int = 5, min_score: Optional[float] = None) -> List[Dict[str, Any]]:
        """Renvoie les k chunks les plus proches de la question.

        min_score (entre 0 et 1) permet d'écarter les résultats trop faibles : sans ce
        filtre, FAISS renvoie toujours k résultats, même s'ils n'ont rien à voir.
        Le score renvoyé est en pourcentage (cosinus x 100).
        """
        if self.index is None or not self.document_chunks:
            logger.warning("Recherche impossible : l'index n'est pas chargé.")
            return []
        if self.mistral_client is None:
            logger.error("Recherche impossible : MISTRAL_API_KEY manquante.")
            return []

        try:
            query_embedding = self._embed([query_text])
        except Exception as e:
            logger.error(f"Erreur API pendant l'embedding de la question : {e}")
            return []

        faiss.normalize_L2(query_embedding)

        # si on filtre par score, on demande un peu plus de candidats au départ
        search_k = min(k * 3 if min_score is not None else k, self.index.ntotal)
        scores, indices = self.index.search(query_embedding, search_k)

        results = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.document_chunks):
                continue
            if min_score is not None and raw_score < min_score:
                continue
            chunk = self.document_chunks[idx]
            results.append({
                "score": float(raw_score) * 100,
                "raw_score": float(raw_score),
                "text": chunk["text"],
                "metadata": chunk["metadata"],
            })

        # FAISS renvoie déjà les résultats triés, mais ça ne coûte rien de s'en assurer
        results.sort(key=lambda r: r["score"], reverse=True)
        results = results[:k]
        logger.info(f"{len(results)} chunks retenus pour : '{query_text[:60]}'")
        return results
