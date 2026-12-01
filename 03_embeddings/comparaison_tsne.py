"""
Exercice de la partie 1 : comparer visuellement plusieurs modèles d'embedding.

On encode les mêmes 5 phrases avec Sentence-BERT et mistral-embed (et fastText en
option), puis on projette les vecteurs en 2D avec t-SNE pour les afficher.
Des phrases proches par le sens doivent se retrouver proches sur le graphique.

    python comparaison_tsne.py
    python comparaison_tsne.py --fasttext   (télécharge un modèle d'a peu près 7 Go)
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
from sklearn.manifold import TSNE

corpus = [
    "Le projet de rénovation de la mairie avance.",
    "Une nouvelle école sera inaugurée le mois prochain.",
    "Les travaux de la route principale sont terminés.",
    "La bibliothèque municipale organise une exposition.",
    "Un plan de développement durable a été adopté.",
]


def reduire_2d(embeddings):
    # t-SNE impose perplexity < nombre de points. Avec 5 phrases, la valeur par
    # défaut (30) fait planter le script, donc je la descends à 3.
    tsne = TSNE(n_components=2, perplexity=3, random_state=0)
    return tsne.fit_transform(np.array(embeddings))


def afficher(points, titre, couleur):
    plt.figure(figsize=(8, 6))
    plt.scatter(points[:, 0], points[:, 1], color=couleur)
    for i, txt in enumerate(corpus):
        plt.annotate(txt, (points[i, 0], points[i, 1]), fontsize=9)
    plt.title(titre)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")


def embeddings_sbert():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return model.encode(corpus)


def embeddings_mistral():
    from mistralai.client import Mistral

    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    response = client.embeddings.create(model="mistral-embed", inputs=corpus)
    return [item.embedding for item in response.data]


def embeddings_fasttext():
    import fasttext
    import fasttext.util

    fasttext.util.download_model("fr", if_exists="ignore")
    ft = fasttext.load_model("cc.fr.300.bin")
    return [ft.get_sentence_vector(text) for text in corpus]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasttext", action="store_true", help="ajoute la comparaison avec fastText")
    args = parser.parse_args()

    load_dotenv()

    afficher(reduire_2d(embeddings_sbert()), "Embeddings Sentence-BERT (t-SNE)", "blue")
    afficher(reduire_2d(embeddings_mistral()), "Embeddings Mistral (t-SNE)", "green")
    if args.fasttext:
        afficher(reduire_2d(embeddings_fasttext()), "Embeddings fastText (t-SNE)", "orange")

    plt.show()
