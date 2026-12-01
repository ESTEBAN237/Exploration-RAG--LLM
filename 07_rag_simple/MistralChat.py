"""
Premier RAG : le chatbot de l'étape 6, mais qui va chercher ses réponses
dans les documents de la mairie avant de répondre.

À chaque question :
    1. on cherche les chunks les plus proches dans l'index FAISS
    2. on les colle dans le prompt comme CONTEXTE
    3. le LLM répond en s'appuyant uniquement sur ce contexte

Lancement :
    python indexer.py
    streamlit run MistralChat.py
"""

import logging

import streamlit as st
from mistralai.client import Mistral

try:
    from utils.config import APP_TITLE, CHAT_MODEL, COMMUNE_NAME, MISTRAL_API_KEY, SEARCH_K
    from utils.vector_store import VectorStoreManager
except ImportError as e:
    st.error(f"Erreur d'import : {e}. Lance l'application depuis le dossier 07_rag_simple.")
    st.stop()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")

st.set_page_config(page_title=APP_TITLE, page_icon="🏛️")

if not MISTRAL_API_KEY:
    st.error("Clé API Mistral introuvable. Ajoute MISTRAL_API_KEY dans le fichier .env.")
    st.stop()

client = Mistral(api_key=MISTRAL_API_KEY)


@st.cache_resource  # l'index est chargé une seule fois, pas à chaque message
def get_vector_store_manager():
    manager = VectorStoreManager(client=client)
    if manager.index is None or not manager.document_chunks:
        return None
    return manager


vector_store_manager = get_vector_store_manager()
if vector_store_manager is None:
    st.error("L'index FAISS n'a pas pu être chargé.")
    st.warning("Lance d'abord 'python indexer.py' pour créer la base de connaissances.")
    st.stop()


# Le contexte et la question sont injectés avec .format() au moment de la requête
SYSTEM_PROMPT = f"""Tu es un assistant virtuel expert pour la mairie de {COMMUNE_NAME}.
Ta mission est de répondre aux questions des citoyens de manière précise, factuelle et polie,
en te basant **exclusivement** sur les informations du CONTEXTE ci dessous.

Instructions :
1. Base ta réponse UNIQUEMENT sur le CONTEXTE. N'invente aucune information.
2. Si le CONTEXTE contient la réponse, synthétise la clairement.
3. Sinon, réponds poliment que tu n'as pas trouvé l'information dans la base de connaissances
   et suggère de contacter directement les services de la mairie.
4. Ne réponds pas aux questions hors sujet (sans lien avec la mairie ou le contexte).
5. Si possible, mentionne la source (nom du fichier) indiquée dans le contexte.
6. Garde des réponses concises et faciles à comprendre.

CONTEXTE :
{{context_str}}

QUESTION DU CITOYEN :
{{question}}

RÉPONSE DE L'ASSISTANT :"""


def generer_reponse(prompt_messages):
    try:
        response = client.chat.complete(
            model=CHAT_MODEL,
            messages=prompt_messages,
            temperature=0.1,  # basse, pour coller au contexte plutôt qu'improviser
        )
        if response.choices:
            return response.choices[0].message.content
        return "Désolé, je n'ai pas pu générer de réponse."
    except Exception as e:
        logging.exception("Erreur pendant l'appel à l'API Mistral")
        st.error(f"Erreur lors de l'appel à l'API Mistral : {e}")
        return "Une erreur technique m'empêche de répondre, réessayez plus tard."


if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": f"Bonjour, je suis l'assistant virtuel de la mairie de {COMMUNE_NAME}. Comment puis-je vous aider ?",
    }]

st.title(APP_TITLE)
st.caption(f"Assistant virtuel pour {COMMUNE_NAME} | Modèle : {CHAT_MODEL}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input(f"Posez votre question sur {COMMUNE_NAME}..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # 1. recherche des passages pertinents
    search_results = vector_store_manager.search(prompt, k=SEARCH_K)

    # 2. mise en forme du contexte, avec la source de chaque extrait
    if search_results:
        context_str = "\n\n".join(
            f"Source : {res['metadata'].get('source', 'inconnue')} (score : {res['score']:.1f}%)\n"
            f"Contenu : {res['text']}"
            for res in search_results
        )
    else:
        context_str = "Aucune information pertinente trouvée dans la base de connaissances."

    # 3. prompt final. Pas d'historique ici, chaque question est traitée seule :
    # c'est plus simple et ça évite que d'anciens contextes se mélangent.
    final_prompt = SYSTEM_PROMPT.format(context_str=context_str, question=prompt)
    messages_for_api = [{"role": "user", "content": final_prompt}]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.text("...")
        response_content = generer_reponse(messages_for_api)
        placeholder.write(response_content)

    st.session_state.messages.append({"role": "assistant", "content": response_content})

st.divider()
st.caption(f"Propulsé par Mistral AI et FAISS | Mairie de {COMMUNE_NAME} | Esteban MEZAZEM")
