# Exploration RAG & LLM

Projet réalisé en suivant la formation OpenClassrooms **« Mettez en place un RAG pour un LLM »**.
L'objectif : construire pas à pas un assistant capable de répondre aux questions des citoyens
d'une mairie (fictive) à partir de ses propres documents, au lieu de se contenter des
connaissances générales du modèle.

Le dépôt suit l'ordre dans lequel j'ai travaillé : chaque dossier numéroté correspond à une
étape, des premiers tests avec un LLM en local jusqu'à l'application complète avec
classification des questions, feedback utilisateur et évaluation RAGAS.

## Le principe du RAG en deux mots

Un LLM ne connaît pas les horaires de la mairie de Triffouillis-sur-Loire ni le budget de
ses projets. Le RAG (Retrieval Augmented Generation) consiste à aller chercher les passages
utiles dans les documents, puis à les donner au modèle dans le prompt pour qu'il réponde
en s'appuyant dessus.

```
 Documents (PDF, DOCX, CSV, images, audio)
        |  extraction du texte  (étape 2)
        v
 Texte / Markdown
        |  découpage en chunks  (étape 4)
        v
 Chunks
        |  embeddings mistral-embed  (étape 3)
        v
 Index FAISS  <====  question de l'utilisateur, transformée en vecteur
        |
        |  les k chunks les plus proches  (étape 5)
        v
 Prompt = consignes + extraits + question
        |
        v
 Mistral  >  réponse avec ses sources  (étapes 6 à 8)
```

## Le cas d'usage

La formation fournit le corpus d'une commune imaginaire, **Triffouillis-sur-Loire** (dossier
`data/documents`) :

* `projets/` : fiches de projets municipaux en PDF et un CSV récapitulatif
* `instances/` : procès verbaux du conseil, bulletins municipaux, règlement municipal
* `evenements/` : annonces d'événements en DOCX et une affiche en PNG
* `demandes citoyennes/` : courriers de citoyens en DOCX
* `budget/` : budget 2024 en CSV
* `communication/` : affichage d'accueil (PDF), logo (WEBP) et discours des voeux du maire (WAV)

Les formats sont volontairement variés : une bonne partie du travail consiste justement
à en sortir du texte exploitable.

## Organisation du dépôt

```
01_llm_local/          faire tourner un LLM open source avec transformers
02_extraction/         PDF, OCR, audio, conversion du corpus en Markdown avec Docling
03_embeddings/         similarité entre textes, comparaison de modèles, visualisation t-SNE
04_decoupage/          trois stratégies de chunking
05_index_faiss/        premier vector store, puis index sur tout le corpus
06_chatbot_simple/     chatbot Streamlit + Mistral, sans RAG
07_rag_simple/         le même chatbot branché sur l'index FAISS
08_rag_complet/        application finale (classification, sources, feedback, tests)
09_evaluation/         évaluation du RAG avec RAGAS
data/documents/        corpus d'origine
data/markdown/         le corpus converti en Markdown par Docling 
requirements.txt       dépendances des étapes 1 à 5
```

## Installation

Prévu pour Python 3.10 ou plus. J'ai développé sous Windows, les commandes ci dessous sont donc pour PowerShell.

```powershell
git clone https://github.com/ESTEBAN237/Exploration-RAG--LLM.git
cd Exploration-RAG--LLM

python -m venv venv
venv\Scripts\activate

# clé API Mistral (gratuite sur https://console.mistral.ai/)
copy .env.example .env
# puis ouvrir .env et remplacer ta_cle_api_mistral par sa clé
```

Chaque partie a ses dépendances, pour ne pas installer Whisper ou PyTorch quand on veut
juste lancer l'application :

```powershell
pip install -r requirements.txt                    # scripts des étapes 1 à 5 (lourd)
pip install -r 08_rag_complet\requirements.txt     # application RAG complète
pip install -r 09_evaluation\requirements.txt      # évaluation RAGAS
```

Le fichier `.env` est lu par tous les scripts, il suffit d'en avoir un seul à la racine.
Il est dans le `.gitignore` : la clé ne part jamais sur GitHub.

## Le parcours, étape par étape

### 1. Un LLM en local (`01_llm_local`)

`generation_chocolatine.py` charge **Chocolatine 3B**, un petit modèle open source spécialisé
en français, et lui pose une question. On y voit tout le cycle : tokenizer, `generate()`,
décodage. J'y compare aussi un prompt brut avec le *chat template* du modèle, qui est le
format sur lequel un modèle Instruct a été entraîné.

### 2. Extraire le texte des documents (`02_extraction`)

Avant de faire quoi que ce soit, il faut transformer des PDF, des images et un fichier audio
en texte.

| Script | Outil | Usage |
|---|---|---|
| `extraction_pypdf2.py` | PyPDF2 | texte brut page par page, aucune mise en forme |
| `extraction_markitdown.py` | MarkItDown | sortie Markdown |
| `extraction_pymupdf4llm.py` | PyMuPDF4LLM | Markdown pensé pour les LLM (titres, tableaux) |
| `ocr_easyocr.py` | EasyOCR | OCR local de l'affiche du marché de Noël |
| `ocr_got.py` | GOT OCR 2.0 | OCR par modèle de vision (GPU requis, testé sur Colab) |
| `ocr_mistral.py` | API Mistral OCR | OCR dans le cloud, renvoie du Markdown |
| `transcription_whisper.py` | Whisper | transcription du discours des voeux |
| `conversion_docling_cli.py` | Docling (CLI) | exercice : convertir tout le corpus en Markdown via subprocess |
| `conversion_docling.py` | Docling (API Python) | même chose, plus rapide, c'est lui qui a produit `data/markdown` |

Tous les scripts prennent un chemin en argument et utilisent un fichier du corpus par défaut,
par exemple `python 02_extraction\ocr_easyocr.py`.

Ce que j'en retiens : la qualité de l'extraction conditionne tout le reste. Dans
`data/markdown`, la transcription automatique du discours contient pas mal d'erreurs, et
certains titres du règlement municipal n'ont pas été reconnus. Ces défauts se retrouvent
ensuite dans les chunks.

### 3. Les embeddings (`03_embeddings`)

Un embedding transforme un texte en vecteur, de façon à ce que deux textes de sens proche
aient des vecteurs proches.

* `similarite_sentence_transformers.py` : modèle open source `all-MiniLM-L6-v2`, similarité
  cosinus codée à la main entre une question et deux documents
* `similarite_mistral.py` : la même chose avec `mistral-embed` (vecteurs de 1024 dimensions),
  sur de vrais extraits du corpus, avec la matrice de similarité
* `comparaison_tsne.py` : exercice de comparaison de modèles (Sentence-BERT, Mistral, fastText
  en option) avec une projection t-SNE en 2D
* `embeddings_corpus.py` : embeddings de tout le corpus Markdown et visualisation 3D interactive
  avec Plotly, colorée par catégorie de document

### 4. Le découpage en chunks (`04_decoupage`)

On n'indexe pas un document entier : on le découpe en morceaux pour que la recherche
renvoie le passage précis qui répond à la question.

* `decoupage_recursif.py` : `RecursiveCharacterTextSplitter` de LangChain, taille fixe avec
  chevauchement. Les paramètres se changent en ligne de commande (`--size 300 --overlap 150`)
* `decoupage_markdown.py` : découpage sur les titres Markdown, chaque section devient un chunk
  et garde son titre en métadonnée
* `decoupage_semantique.py` : exercice avec spaCy, on regroupe des phrases entières sans jamais
  couper une phrase en deux

### 5. L'index vectoriel FAISS (`05_index_faiss`)

* `index_faiss_demo.py` : cinq phrases, un `IndexFlatL2`, une question, les trois plus proches
* `index_faiss_corpus.py` : tout le corpus Markdown découpé en chunks, indexé, puis interrogeable
  en ligne de commande

```powershell
python 05_index_faiss\index_faiss_corpus.py --build
python 05_index_faiss\index_faiss_corpus.py "Quand a lieu le marché de Noël ?"
```

Point important : FAISS ne stocke que les vecteurs. Il faut sauvegarder les textes à côté
(ici `chunks.json`) dans le même ordre, sinon impossible de savoir à quoi correspond un résultat.

### 6. Chatbot simple, sans RAG (`06_chatbot_simple`)

Une interface de chat Streamlit branchée sur l'API Mistral, avec historique de conversation
dans `st.session_state`. Il sert de point de comparaison : il répond bien aux questions
générales, mais n'a aucun moyen de connaître les informations propres à la commune.

```powershell
cd 06_chatbot_simple
streamlit run app.py
```

### 7. Premier RAG (`07_rag_simple`)

Le même chatbot, mais chaque question déclenche une recherche dans l'index FAISS et les
extraits trouvés sont injectés dans le prompt avec la consigne de répondre uniquement à
partir de ce contexte.

```powershell
cd 07_rag_simple
python indexer.py
streamlit run MistralChat.py
```

### 8. Application RAG complète (`08_rag_complet`)

La version finale, organisée en modules :

```
MistralChat.py               interface Streamlit
indexer.py                   construction de l'index
pages/1_Feedback_Viewer.py   tableau de bord des feedbacks
utils/config.py              paramètres (modèles, taille des chunks, chemins...)
utils/data_loader.py         lecture PDF, DOCX, TXT, MD, CSV, Excel
utils/vector_store.py        chunks, embeddings, index FAISS, recherche
utils/query_classifier.py    la question a t elle besoin du RAG ?
utils/prompts.py             prompts système
utils/rag_pipeline.py        la chaîne complète, de la question à la réponse
utils/database.py            historique et feedbacks en SQLite
tests/                       tests pytest (sans appel à l'API)
```

Ce qui a été ajouté par rapport à l'étape 7 :

* **Classification des questions** : un « bonjour » ne déclenche pas de recherche. Le tri se
  fait du moins coûteux au plus coûteux : expressions régulières, puis mots clés liés à la
  commune, puis le LLM lui même pour les cas ambigus.
* **Similarité cosinus** : les vecteurs sont normalisés et indexés dans un `IndexFlatIP`, ce
  qui donne un score entre 0 et 100 % plus parlant qu'une distance L2.
* **Score minimum** réglable : sans seuil, FAISS renvoie toujours k résultats, même hors sujet.
* **Prompt engineering** (`utils/prompts.py`) : rôle, style, interdictions, et surtout une
  consigne claire quand l'information n'existe pas, pour limiter les hallucinations.
* **Sources affichées** sous chaque réponse, avec leur score.
* **Feedback** pouce haut / pouce bas enregistré en base SQLite, et une page de statistiques
  (taux de satisfaction global, par mode RAG ou direct, et par jour).

```powershell
cd 08_rag_complet
python indexer.py
streamlit run MistralChat.py
```

Par défaut `indexer.py` lit `data/documents`. Pour indexer plutôt les fichiers Markdown
produits par Docling : `python indexer.py --input-dir ..\data\markdown`.

**Tests** : la logique est testée sans réseau grâce à un faux client Mistral
(`tests/fakes.py`) qui produit des embeddings déterministes.

```powershell
cd 08_rag_complet
python -m pytest tests
```

### 9. Évaluation avec RAGAS (`09_evaluation`)

Pour mesurer la qualité du RAG autrement qu'« à l'oeil », RAGAS calcule quatre scores :

| Métrique | Ce qu'elle mesure | Ce qu'elle évalue |
|---|---|---|
| faithfulness | la réponse est fidèle au contexte, sans invention | la génération |
| answer_relevancy | la réponse répond bien à la question posée | la génération |
| context_precision | les extraits récupérés sont pertinents | la recherche |
| context_recall | les extraits contiennent toute l'info nécessaire | la recherche |

`jeu_de_test.py` contient six questions avec leur réponse attendue, dont une volontairement
hors sujet (la météo). Le script fait passer ces questions dans le pipeline de l'étape 8 et
enregistre le détail des scores dans un CSV.

```powershell
cd 09_evaluation
python evaluation_ragas.py              # avec le vrai pipeline (index de l'étape 8 requis)
python evaluation_ragas.py --exemple    # avec les données d'exemple de la formation
python evaluation_ragas.py --min-score 0.75   # pour comparer l'effet du seuil
```

## Choix techniques et différences avec le code de la formation

* **SDK Mistral à jour** : le code de la formation utilisait `mistralai 0.4.2` (`MistralClient`,
  `ChatMessage`), qui n'est plus maintenu. Tout le dépôt utilise maintenant le client actuel
  (`from mistralai.client import Mistral`, `client.chat.complete`, `client.embeddings.create`).
* **LangChain** : seul le paquet `langchain-text-splitters` est utilisé. L'import
  `langchain.text_splitter` de la formation ne fonctionne plus avec LangChain 1.x.
* **Embeddings en échec** : la version d'origine remplaçait un lot raté par des vecteurs nuls.
  Ici l'indexation s'arrête, pour ne pas produire un index faux sans s'en rendre compte.
* **Feedback** : le composant `streamlit-feedback` n'étant plus maintenu, j'utilise `st.feedback`,
  intégré à Streamlit.
* **Corrections** : date par défaut figée au démarrage dans la base, import cassé dans
  `indexer.py`, graphique Plotly invalide dans la page de feedback.

## Limites et pistes d'amélioration

* Les images et l'audio ne sont pas indexés par l'application : il faudrait brancher l'OCR et
  Whisper de l'étape 2 dans `data_loader.py`, ou indexer directement `data/markdown`.
* Le découpage est uniquement par taille. Un découpage par titres Markdown, avec un découpage
  récursif pour les sections trop longues, serait plus adapté au règlement municipal.
* Pas de mémoire de conversation dans le RAG : chaque question est traitée seule.
* L'index FAISS est entièrement reconstruit à chaque ajout de document.

## Technologies

Python, Mistral AI (chat, embeddings, OCR), FAISS, LangChain text splitters, Streamlit,
SQLAlchemy / SQLite, Docling, PyPDF2, MarkItDown, PyMuPDF4LLM, EasyOCR, Whisper,
sentence-transformers, spaCy, scikit-learn, Plotly, RAGAS, pytest.

## Auteur

Esteban MEZAZEM, élève ingénieur en informatique et IA à Polytech Dijon.
[GitHub](https://github.com/ESTEBAN237) · [LinkedIn](https://www.linkedin.com/in/esteban-mezazem-321841359/)
