"""
Assistant RAG complet de la mairie de Triffouillis-sur-Loire.

Par rapport au RAG simple (07_rag_simple) on ajoute :
    * la classification des questions (RAG ou réponse directe)
    * le choix du modèle, du nombre de documents et d'un score minimum dans la barre latérale
    * l'affichage des sources utilisées
    * l'enregistrement de chaque échange en base SQLite + feedback pouce haut / pouce bas
    * une page d'analyse des feedbacks (pages/1_Feedback_Viewer.py)

Lancement :
    python indexer.py          (une seule fois, pour créer l'index)
    streamlit run MistralChat.py
"""

import datetime
import logging

import streamlit as st
from mistralai.client import Mistral

from utils.config import APP_TITLE, COMMUNE_NAME, MISTRAL_API_KEY, SEARCH_K
from utils.database import log_interaction, update_feedback
from utils.query_classifier import QueryClassifier
from utils.rag_pipeline import answer_question
from utils.vector_store import VectorStoreManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")

st.set_page_config(page_title=APP_TITLE, page_icon="🏛️", layout="wide")

MODEL_OPTIONS = {
    "mistral-small-latest": "Mistral Small (rapide)",
    "mistral-large-latest": "Mistral Large (plus précis)",
}


# st.cache_resource : ces objets sont créés une seule fois et partagés entre les
# reruns de Streamlit. Sans ça, l'index FAISS serait relu à chaque message.
@st.cache_resource
def get_mistral_client():
    return Mistral(api_key=MISTRAL_API_KEY)


@st.cache_resource
def get_vector_store():
    return VectorStoreManager(client=get_mistral_client())


@st.cache_resource
def get_query_classifier():
    return QueryClassifier(client=get_mistral_client())


if not MISTRAL_API_KEY:
    st.error("La clé API Mistral (MISTRAL_API_KEY) n'est pas configurée dans le fichier .env.")
    st.stop()

client = get_mistral_client()
vector_store = get_vector_store()
query_classifier = get_query_classifier()

if vector_store.index is None:
    st.warning("Aucun index trouvé. Lance d'abord `python indexer.py` puis recharge la page.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def afficher_sources(sources, key_prefix):
    with st.expander(f"Sources utilisées ({len(sources)})"):
        for i, source in enumerate(sources):
            meta = source.get("metadata", {})
            st.markdown(
                f"**Source {i + 1} :** `{meta.get('source', 'N/A')}`  \n"
                f"Score de similarité : {source.get('score', 0.0):.1f}%  \n"
                f"Catégorie : `{meta.get('category', 'N/A')}`"
            )
            st.text_area(
                f"Extrait {i + 1}",
                value=source.get("text", "")[:500] + "...",
                height=100,
                disabled=True,
                key=f"{key_prefix}_{i}",
            )


# Barre latérale
with st.sidebar:
    st.title(COMMUNE_NAME)
    st.caption("Assistant virtuel municipal")

    if st.button("Nouvelle conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Paramètres")

    selected_model = st.selectbox(
        "Modèle LLM",
        options=list(MODEL_OPTIONS.keys()),
        format_func=lambda x: MODEL_OPTIONS[x],
    )
    num_docs = st.slider("Nombre de documents à récupérer", 1, 20, SEARCH_K)
    min_score_percent = st.slider(
        "Score minimum de similarité", 0, 100, 75, step=5, format="%d%%",
        help="Les extraits en dessous de ce score sont ignorés. "
             "Trop haut, on rate des infos ; trop bas, on ajoute du bruit dans le contexte.",
    )

    st.divider()
    nb_vecteurs = vector_store.index.ntotal if vector_store.index is not None else 0
    st.markdown(f"**Chunks indexés :** {nb_vecteurs}")

    if st.session_state.messages:
        conversation = "\n\n".join(
            f"{'Utilisateur' if m['role'] == 'user' else 'Assistant'} : {m['content']}"
            for m in st.session_state.messages
        )
        now = datetime.datetime.now()
        header = f"Conversation avec l'assistant de {COMMUNE_NAME}\nDate : {now:%d/%m/%Y %H:%M}\n\n"
        st.download_button(
            "Télécharger la conversation",
            data=header + conversation,
            file_name=f"conversation_{now:%Y%m%d_%H%M}.txt",
            mime="text/plain",
            width="stretch",
        )


st.title(APP_TITLE)
st.caption(f"Posez vos questions sur {COMMUNE_NAME}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            afficher_sources(message["sources"], key_prefix=f"src_{message['timestamp']}")

if prompt := st.chat_input("Posez votre question ici..."):
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "timestamp": datetime.datetime.now().isoformat()}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Recherche dans les documents et génération de la réponse...")

        try:
            result = answer_question(
                prompt,
                vector_store=vector_store,
                classifier=query_classifier,
                client=client,
                model=selected_model,
                k=num_docs,
                min_score=min_score_percent / 100,
            )
        except Exception as e:
            logging.exception("Erreur pendant le traitement de la question")
            placeholder.error(f"Une erreur s'est produite : {e}")
            st.stop()

        placeholder.markdown(result["answer"])
        meta = result["metadata"]
        if meta["mode"] == "DIRECT":
            st.caption("Réponse directe, sans consultation des documents.")
        elif not result["sources"]:
            st.caption("Aucun extrait assez pertinent trouvé dans les documents.")

        timestamp = datetime.datetime.now().isoformat()
        if result["sources"]:
            afficher_sources(result["sources"], key_prefix=f"src_{timestamp}")

        interaction_id = log_interaction(
            query=prompt,
            response=result["answer"],
            sources=result["sources"],
            metadata=meta,
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "timestamp": timestamp,
        "interaction_id": interaction_id,
    })


# Feedback sur la dernière réponse
last_answer = next((m for m in reversed(st.session_state.messages) if m["role"] == "assistant"), None)
interaction_id = last_answer.get("interaction_id") if last_answer else None

if interaction_id:
    st.write("Cette réponse vous a été utile ?")
    # st.feedback renvoie 1 pour pouce haut, 0 pour pouce bas, None tant qu'on n'a pas cliqué.
    # (la formation utilisait le composant streamlit-feedback, qui n'est plus maintenu)
    score = st.feedback("thumbs", key=f"feedback_{interaction_id}")
    if score is not None:
        comment = st.text_input("Un commentaire ? (optionnel)", key=f"comment_{interaction_id}")
        if st.button("Envoyer mon avis", key=f"send_{interaction_id}"):
            label = "positif" if score == 1 else "négatif"
            if update_feedback(interaction_id, label, comment or None, score):
                st.toast("Merci pour votre retour !")
            else:
                st.toast("Erreur lors de l'enregistrement de votre retour.")
else:
    st.caption("Posez une question pour pouvoir donner votre avis sur la réponse.")
