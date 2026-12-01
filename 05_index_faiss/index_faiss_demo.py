"""
Premier vector store avec FAISS, sur 5 phrases.

>  on calcule l'embedding de chaque phrase avec mistral-embed
>  on les range dans un index FAISS (IndexFlatL2 = recherche exacte par distance euclidienne)
>  on encode une question et on récupère les 3 phrases les plus proches
"""

import os

import faiss
import numpy as np
from dotenv import load_dotenv
from mistralai.client import Mistral

load_dotenv()
client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])


def embed_text(text):
    response = client.embeddings.create(model="mistral-embed", inputs=[text])
    return response.data[0].embedding


documents = [
    "La mairie est ouverte du lundi au vendredi de 9h à 17h.",
    "Le règlement municipal interdit le stationnement devant les écoles.",
    "Les horaires des déchetteries varient selon les saisons.",
    "Les demandes de passeport se font uniquement sur rendez-vous.",
    "Les aides sociales sont disponibles sous conditions de revenus.",
]

# FAISS travaille en float32, autant le préciser tout de suite
embeddings = np.array([embed_text(doc) for doc in documents], dtype="float32")

dimension = embeddings.shape[1]  # 1024 pour mistral-embed
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print(f"{index.ntotal} vecteurs dans l'index.")

query = "Quels sont les horaires d'ouverture de la mairie ?"
query_embedding = np.array([embed_text(query)], dtype="float32")

# search renvoie les distances et les positions des k plus proches voisins.
# Avec L2, plus la distance est petite, plus c'est proche.
k = 3
distances, indices = index.search(query_embedding, k)

print(f"\nQuestion : {query}\nRésultats les plus pertinents :\n")
for rank, idx in enumerate(indices[0]):
    print(f"{rank + 1}. Document {idx} (distance: {distances[0][rank]:.4f}) : {documents[idx]}")
