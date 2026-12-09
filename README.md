# Document Q&A Assistant Using RAG

Answers questions from text documents using Retrieval-Augmented Generation.

## Stack
- Embeddings: sentence-transformers (all-MiniLM-L6-v2)
- Vector store: FAISS
- LLM: llama3.2:3b via Ollama (runs locally)

## Files
- rag.py: full pipeline (load, chunk, embed, retrieve, generate, chat loop)
- data/: two Wikipedia articles (Photosynthesis, Solar System)
- report.txt: project report with evaluation results

## Setup
pip install sentence-transformers faiss-cpu requests numpy
ollama pull llama3.2:3b

## Run
python rag.py

Then ask questions at the Q: prompt. Type exit to stop.
