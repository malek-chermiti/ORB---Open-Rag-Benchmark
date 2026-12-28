# ORB — Open Rag Benchmark

API FastAPI pour tester et comparer plusieurs stratégies RAG avec Pinecone et Ollama (`qwen2.5:3b`).

## Architecture

- `app/main.py` : démarrage de FastAPI
- `app/config.py` : lecture de `.env`
- `app/api/` : routes d'upload et de questions
- `app/services/` : extraction, découpage, Pinecone, Ollama et pipeline
- `app/strategies/` : les 11 stratégies (ajoutées plus tard)
- `app/selector/` : choix de la stratégie (ajouté plus tard)
- `app/static/` : interface et graphiques (ajoutés plus tard)
- `benchmark/` : questions et résultats
- `tests/` : tests

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configuration

Renseignez les variables dans `.env` à la racine du projet :

- `PINECONE_API_KEY` : clé API Pinecone
- `PINECONE_INDEX_NAME` : nom de l'index Pinecone existant
- `PINECONE_NAMESPACE` : namespace Pinecone (optionnel, `default` par défaut)
- `OLLAMA_BASE_URL` : URL d'Ollama (`http://localhost:11434` par défaut)
- `OLLAMA_MODEL` : modèle Ollama (`qwen2.5:3b` par défaut)

## Lancement

```powershell
uvicorn app.main:app --reload
```
