"""
Génération des embeddings de tout le corpus de la mairie avec mistral-embed,
puis visualisation en 3D avec t-SNE + Plotly.

Entrée : les fichiers Markdown produits par Docling (data/markdown).
Ici un document = un vecteur, on ne découpe pas encore en chunks (c'est l'étape 4).
Le graphique permet déjà de voir si les documents d'une même catégorie
(projets, événements, instances...) se regroupent.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv
from mistralai.client import Mistral
from sklearn.manifold import TSNE

load_dotenv()

api_key = os.environ["MISTRAL_API_KEY"]
model = "mistral-embed"
client = Mistral(api_key=api_key)

# dossier contenant les fichiers Markdown générés par Docling
input_dir = Path(__file__).resolve().parent.parent / "data" / "markdown"


def charger_documents():
    files = sorted(input_dir.rglob("*.md"))
    print(f"{len(files)} fichiers Markdown trouvés.")

    documents = []
    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        # Docling laisse des balises <!-- image --> qui n'apportent rien au sens
        text = text.replace("<!-- image -->", "").strip()
        if text:
            documents.append({
                "filename": str(file_path.relative_to(input_dir)),
                "category": file_path.parent.name,
                "text": text,
            })
    return documents


def generer_embeddings(documents, batch_size=10):
    """Appelle l'API par lots pour ne pas envoyer une requête par document."""
    all_embeddings = []

    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        texts = [doc["text"] for doc in batch]

        response = client.embeddings.create(model=model, inputs=texts)

        for doc, embedding in zip(batch, response.data):
            all_embeddings.append({**doc, "embedding": embedding.embedding})

        print(f"{len(all_embeddings)}/{len(documents)} documents traités.")

    print("Création des embeddings terminée.")
    if all_embeddings:
        print("Dimension du premier vecteur :", len(all_embeddings[0]["embedding"]))
    return all_embeddings


def affichage3D(all_embeddings):
    if not all_embeddings:
        return

    print("Réduction de dimension en cours...")

    # on extrait les vecteurs dans une matrice numpy 
    embeddings_matrix = np.array([item["embedding"] for item in all_embeddings])

    # la perplexité doit rester inférieure au nombre de points
    n_samples = embeddings_matrix.shape[0]
    perplexity_val = min(30, max(1, n_samples - 1))

    # t-SNE en 3 dimensions
    tsne = TSNE(n_components=3, perplexity=perplexity_val, random_state=42)
    reduced_embeddings = tsne.fit_transform(embeddings_matrix)

    df = pd.DataFrame({
        "x": reduced_embeddings[:, 0],
        "y": reduced_embeddings[:, 1],
        "z": reduced_embeddings[:, 2],
        "filename": [item["filename"] for item in all_embeddings],
        "categorie": [item["category"] for item in all_embeddings],
    })

    # nuage de points 3D, une couleur par catégorie de document
    fig = px.scatter_3d(
        df,
        x="x",
        y="y",
        z="z",
        color="categorie",
        hover_name="filename",
        title="Visualisation 3D des embeddings du corpus (t-SNE)",
        labels={"x": "Dimension 1", "y": "Dimension 2", "z": "Dimension 3"},
    )
    fig.show()


if __name__ == "__main__":
    documents = charger_documents()
    all_embeddings = generer_embeddings(documents)
    affichage3D(all_embeddings)
