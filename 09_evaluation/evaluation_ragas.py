"""
Évaluation du RAG avec RAGAS.

Quatre métriques, toutes notées entre 0 et 1 :
    faithfulness       la réponse est elle fidèle au contexte (pas d'hallucination) ?
    answer_relevancy   la réponse répond elle vraiment à la question ?
    context_precision  les extraits récupérés sont ils pertinents ?
    context_recall     les extraits contiennent ils toute l'info de la réponse attendue ?

Les deux premières jugent la génération, les deux dernières jugent la recherche.
C'est ce qui permet de savoir quoi corriger : le prompt ou le retrieval.

RAGAS utilise lui même un LLM comme "juge" (ici Mistral Large) : chaque évaluation
consomme donc des appels API.

    python evaluation_ragas.py             réponses générées par le vrai pipeline (index requis)
    python evaluation_ragas.py --exemple   données d'exemple du notebook, sans index
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from jeu_de_test import EXEMPLE_ANSWERS, EXEMPLE_CONTEXTS, GROUND_TRUTHS, QUESTIONS

HERE = Path(__file__).resolve().parent
RAG_DIR = HERE.parent / "08_rag_complet"

load_dotenv()


def generer_avec_le_pipeline(k=5, min_score=None):
    """Fait passer chaque question dans le RAG de l'étape 8 et récupère réponse + contextes."""
    sys.path.insert(0, str(RAG_DIR))
    from mistralai.client import Mistral
    from utils.config import CHAT_MODEL
    from utils.query_classifier import QueryClassifier
    from utils.rag_pipeline import answer_question
    from utils.vector_store import VectorStoreManager

    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    store = VectorStoreManager(client=client)
    if store.index is None:
        sys.exit("Pas d'index : lance d'abord 'python indexer.py' dans 08_rag_complet.")
    classifier = QueryClassifier(client=client)

    answers, contexts = [], []
    for question in QUESTIONS:
        result = answer_question(question, store, classifier, client, CHAT_MODEL, k=k, min_score=min_score)
        answers.append(result["answer"])
        # RAGAS a besoin d'au moins un contexte par ligne, même en mode direct
        contexts.append([s["text"] for s in result["sources"]] or ["Aucun contexte récupéré."])
        print(f"[{result['metadata']['mode']}] {question}")
    return answers, contexts


def construire_dataset(answers, contexts):
    from ragas import EvaluationDataset

    return EvaluationDataset.from_list([
        {
            "user_input": q,
            "response": a,
            "retrieved_contexts": c,
            "reference": gt,
        }
        for q, a, c, gt in zip(QUESTIONS, answers, contexts, GROUND_TRUTHS)
    ])


def evaluer(dataset):
    from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    api_key = os.environ["MISTRAL_API_KEY"]
    llm = ChatMistralAI(api_key=api_key, model="mistral-large-latest", temperature=0.1)
    embeddings = MistralAIEmbeddings(api_key=api_key, model="mistral-embed")

    return evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exemple", action="store_true",
                        help="utilise les réponses d'exemple du notebook au lieu du pipeline")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=None,
                        help="score minimum entre 0 et 1 (ex: 0.75), pour comparer plusieurs réglages")
    args = parser.parse_args()

    if args.exemple:
        answers, contexts = EXEMPLE_ANSWERS, EXEMPLE_CONTEXTS
    else:
        answers, contexts = generer_avec_le_pipeline(args.k, args.min_score)

    results = evaluer(construire_dataset(answers, contexts))
    print("\nScores moyens :")
    print(results)

    df = results.to_pandas()
    out = HERE / ("resultats_exemple.csv" if args.exemple else "resultats_pipeline.csv")
    df.to_csv(out, index=False, encoding="utf-8")
    pd.set_option("display.max_colwidth", 60)
    print(f"\nDétail par question enregistré dans {out.name}")
