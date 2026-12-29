# RAG Document Question Answering

Ask questions about your PDF documents and get answers based on their content. The project has two parts: an **evaluation notebook** to compare settings, and a **Streamlit app** to use the system.

## Architecture

```text
Indexing:   PDF -> chunks -> embeddings -> vector store (Chroma or Pinecone)
                                                 |
Answering:  question -> retrieve 5 chunks -> local LLM (Ollama) -> answer + sources
```

## Features

- Upload and index several PDF files
- Read each answer with the text passages used to produce it
- Choose a local model: `gemma3`, `llama3` or `mistral`
- Store vectors locally (Chroma) or in the cloud (Pinecone)
- Run a batch of test questions from a JSON file

## How it works

| Step | Choice |
|---|---|
| Chunking | 400 characters, overlap 16 |
| Embeddings | `thenlper/gte-small` |
| Retrieval | 5 closest chunks |
| Generation | Local model through Ollama, using the chunks as context |

## Embedding comparison

A quick test on 5 questions, scored from 1 to 5 by `gemma3`:

| Embedding model | Score | Time |
|---|---|---|
| all-MiniLM-L6-v2 | 4.0 | 594 s |
| gte-small | 3.8 | 742 s |
| gte-large | 3.6 | 3508 s |

The sample is small, so treat these results as indicative.

## Installation

```bash
git clone https://github.com/nebachmanar-lab/Retrieval-Augmented-Generation-RAG-System-for-Document-Question-Answering-.git
cd Retrieval-Augmented-Generation-RAG-System-for-Document-Question-Answering-
pip install streamlit langchain-community langchain-text-splitters langchain-chroma langchain-pinecone pinecone sentence-transformers pypdf ollama
ollama pull gemma3
```

## Usage

```bash
streamlit run app.py
```

For Pinecone, set `PINECONE_API_KEY`. The notebook also needs `openai`, `scikit-learn`, an `OPENROUTER_API_KEY`, and your own PDFs and `questionSource.json`.

## Project structure

| File | Role |
|---|---|
| `app.py` | Streamlit interface |
| `rag_pipeline.py` | Indexing, retrieval and generation |
| `RAG.ipynb` | Evaluation experiments |
