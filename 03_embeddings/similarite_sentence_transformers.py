"""
Embeddings avec un modèle open source de Hugging Face (sentence-transformers).

On encode une question et deux phrases, puis on regarde laquelle est la plus proche
de la question avec la similarité cosinus. C'est exactement ce que fera le RAG plus
tard pour retrouver le bon passage dans les documents de la mairie.
"""

import numpy as np
from sentence_transformers import SentenceTransformer


def cosine_similarity(vec1, vec2):
    """cos(a, b) = a.b / (|a| * |b|), entre -1 et 1."""
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / (norm_vec1 * norm_vec2))


def main():
    print("Chargement du modèle Sentence Transformer...")
    # petit modèle (384 dimensions), rapide sur CPU, mais entraîné surtout sur de l'anglais
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    textes = [
        "Quelles sont les heures d'ouverture de la mairie ?",  # la question du citoyen
        "La mairie de Trifouillis-sur-Loire est ouverte du lundi au vendredi de 8h30 à 17h00.",  # le bon document
        "Le marché hebdomadaire a lieu tous les samedis matin sur la place centrale.",  # hors sujet
    ]

    embeddings = model.encode(textes)
    print("Dimension d'un embedding :", embeddings[0].shape)

    sim_doc1 = cosine_similarity(embeddings[0], embeddings[1])
    sim_doc2 = cosine_similarity(embeddings[0], embeddings[2])

    print(f"\nQuestion : {textes[0]}")
    print(f"Document 1 : {textes[1]}\n  similarité = {sim_doc1:.4f}")
    print(f"Document 2 : {textes[2]}\n  similarité = {sim_doc2:.4f}")

    meilleur = 1 if sim_doc1 > sim_doc2 else 2
    print(f"\nLe document {meilleur} est sémantiquement le plus proche de la question.")


if __name__ == "__main__":
    main()
