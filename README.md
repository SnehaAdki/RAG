# Local RAG Application

This project demonstrates a local Retrieval-Augmented Generation (RAG) workflow using Ollama, ChromaDB, and Python.

## Prerequisites

Install the following before running the project:

- [Python](https://www.python.org/downloads/)
- [Ollama](https://ollama.com/)
- Git, if cloning the project from a repository

## 1. Download the Ollama model

Pull the Llama 3.2 model locally:

```bash
ollama pull llama3.2:3b
```

Start the model with:

```bash
ollama run llama3.2:3b
```

Keep Ollama running while using the RAG application.

## 2. Create and activate a virtual environment

Create the virtual environment:

```bash
python -m venv .rag_env
```

Activate it on macOS or Linux:

```bash
source .rag_env/bin/activate
```

On Windows PowerShell:

```powershell
.rag_env\\Scripts\\Activate.ps1
```

## 3. Install Python dependencies

Install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 4. Ingest the document

Run the ingestion script:

```bash
python ingets.py
```

The script extracts text from the sample PDF, splits it into overlapping chunks, generates embeddings, and stores them in the local ChromaDB database.

## 5. Run the RAG application

Run the RAG application:

```bash
python rag.py
```

## Project output

After ingestion, the local ChromaDB data is stored in:

```text
chroma_db/
```

## Troubleshooting

### Ollama is not responding

Make sure Ollama is running and that the model is available:

```bash
ollama list
```

### ChromaDB compatibility errors

Install the pinned dependency versions from `requirements.txt` inside the activated virtual environment.
