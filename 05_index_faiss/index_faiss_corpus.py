"""
Index FAISS sur tout le corpus de la mairie, puis interrogation.

C'est la suite logique des étapes précédentes :
    Markdown (Docling)  >  découpage en chunks  >  embeddings Mistral  >  index FAISS

Dans ma première version j'indexais chaque document en entier. Le problème, c'est
qu'un long document comme le règlement municipal finit en un seul vecteur qui
"moyenne" plein de sujets différents. En découpant d'abord en chunks, la recherche
peut renvoyer le passage précis qui répond à la question.

Utilisation :
    python index_faiss_corpus.py --build
    python index_faiss_corpus.py "Quels sont les horaires de la mairie ?"
"""

import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mistralai.client import Mistral

load_dotenv()

HERE = Path(__file__).resolve().parent
MARKDOWN_DIR = HERE.parent / "data" / "markdown"
INDEX_FILE = HERE / "faiss_index.idx"
CHUNKS_FILE = HERE / "chunks.json"

MODEL = "mistral-embed"
client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])


def charger_chunks(chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []

    for file_path in sorted(MARKDOWN_DIR.rglob("*.md")):
        text = file_path.read_text(encoding="utf-8").replace("<!-- image -->", "").strip()
        if not text:
            continue

        source = str(file_path.relative_to(MARKDOWN_DIR))
        for morceau in splitter.split_text(text):
            chunks.append({"source": source, "text": morceau})

    print(f"{len(chunks)} chunks créés à partir de {MARKDOWN_DIR}")
    return chunks


def generer_embeddings(textes, batch_size=32):
    vecteurs = []
    for i in range(0, len(textes), batch_size):
        response = client.embeddings.create(model=MODEL, inputs=textes[i:i + batch_size])
        vecteurs.extend(item.embedding for item in response.data)
        print(f"  {len(vecteurs)}/{len(textes)} embeddings")
    return np.array(vecteurs, dtype="float32")


def CreationIndexFaiss(chunks):
    # on transforme la liste de chunks en matrice numpy (une ligne par chunk)
    embedding_matrix = generer_embeddings([c["text"] for c in chunks])
    print("Taille du tableau numpy :", embedding_matrix.shape)

    dimension = embedding_matrix.shape[1]
    print("Dimension :", dimension)

    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_matrix)

    # FAISS ne stocke que les vecteurs. Il faut garder les textes à côté, dans le
    # même ordre, sinon on ne peut pas retrouver à quoi correspond un résultat.
    faiss.write_index(index, str(INDEX_FILE))
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"Index bien enregistré ({index.ntotal} vecteurs) dans {INDEX_FILE.name}")


def Interrogation(question, k=5):
    if not INDEX_FILE.exists():
        print("Pas d'index trouvé, lance d'abord : python index_faiss_corpus.py --build")
        return []

    index = faiss.read_index(str(INDEX_FILE))
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))

    # la question passe par le même modèle d'embedding que les documents
    question_vec = generer_embeddings([question])
    distances, indices = index.search(question_vec, k)

    resultats = []
    print(f"\nQuestion : {question}\n")
    for rang, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
        if idx == -1:  # FAISS renvoie -1 s'il y a moins de k vecteurs dans l'index
            continue
        chunk = chunks[idx]
        resultats.append({**chunk, "distance": float(dist)})
        print(f"{rang}. [{chunk['source']}] distance = {dist:.4f}")
        print("   " + chunk["text"][:300].replace("\n", " ") + "...\n")
    return resultats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", help="question à poser à l'index")
    parser.add_argument("--build", action="store_true", help="(re)construit l'index")
    parser.add_argument("-k", type=int, default=5, help="nombre de résultats")
    args = parser.parse_args()

    if args.build:
        CreationIndexFaiss(charger_chunks())
    if args.question:
        Interrogation(args.question, args.k)
    if not args.build and not args.question:
        parser.print_help()
