"""
Même idée qu'avec sentence-transformers, mais avec le modèle mistral-embed (API).

Ici je compare trois vrais extraits du corpus entre eux : une demande citoyenne sur
la voirie, un passage sur les réunions publiques et l'annonce du marché de Noël.
On affiche la matrice de similarité cosinus pour voir quels textes se ressemblent.
"""

import os

import numpy as np
from dotenv import load_dotenv
from mistralai.client import Mistral
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

api_key = os.environ["MISTRAL_API_KEY"]
model = "mistral-embed"

client = Mistral(api_key=api_key)

texts = [
    """**1. Demande d'information sur l'entretien de la voirie** Madame, Monsieur,

Je me permets de vous écrire afin d'obtenir des renseignements détaillés sur l'entretien de la voirie dans notre quartier, notamment en ce qui concerne les horaires de passage des équipes techniques et les modalités de ramassage des ordures.
Je souhaite mieux comprendre le planning d'intervention et les éventuelles perturbations prévues dans la semaine à venir. Pourriez-vous, s'il vous plaît, me communiquer ces informations ou m'indiquer où je pourrais les consulter ?

Dans l'attente de votre réponse, je vous remercie par avance pour votre aide et votre disponibilité.

Cordialement,
Jean Jean""",
    """Afin de maintenir une transparence totale sur nos activités, des réunions publiques sont régulièrement organisées. Les dates et lieux de ces rencontres sont affichés sur le panneau d'information municipal ainsi que sur notre site officiel.""",
    """La commune de Triffouillis-sur-Loire est heureuse d'annoncer l'édition 2023 de son célèbre Marché de Noël ! Cette année encore, petits et grands pourront se plonger dans la magie des fêtes en découvrant de nombreux exposants et animations festives.""",
]
labels = ["Voirie/Planning", "Réunions publiques", "Marché de Noël"]

# un seul appel API pour les trois textes
response = client.embeddings.create(model=model, inputs=texts)
print("Taille d'un vecteur mistral-embed :", len(response.data[0].embedding))

# on passe en tableau numpy, une ligne par texte
embeddings = np.array([item.embedding for item in response.data])

# matrice 3x3 de similarité cosinus
sim_matrix = cosine_similarity(embeddings)

print("\nMatrice de similarité cosinus")
for i in range(len(texts)):
    for j in range(i + 1, len(texts)):
        print(f"Similarité entre [{labels[i]}] et [{labels[j]}] : {sim_matrix[i][j]:.4f}")

# Petit test en plus
question = "Quelles sont les heures d'ouverture de la mairie ?"
docs = [
    "La mairie de Trifouillis-sur-Loire est ouverte du lundi au vendredi de 8h30 à 17h00.",
    "Le marché hebdomadaire a lieu tous les samedis matin sur la place centrale.",
]
response = client.embeddings.create(model=model, inputs=[question] + docs)
vectors = np.array([item.embedding for item in response.data])
scores = cosine_similarity(vectors[:1], vectors[1:])[0]

print(f"\nQuestion : {question}")
for doc, score in zip(docs, scores):
    print(f"  {score:.4f}  {doc}")
