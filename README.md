# AmbedkarGPT-Intern-Task

Simple command-line Q&A system over a short excerpt from Dr. B.R. Ambedkar's "Annihilation of Caste".

The system:
- Loads the provided `speech.txt`.
- Splits it into manageable chunks.
- Creates embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Stores them in a local ChromaDB vector store.
- Uses Ollama with the Mistral model to answer questions based only on the speech content (RAG pipeline via LangChain).

## Requirements

- Python 3.8+
- Ollama installed locally
- Mistral model pulled in Ollama:
  - `ollama pull mistral`

## Setup

git clone https://github.com/<your-username>/AmbedkarGPT-Intern-Task.git
cd AmbedkarGPT-Intern-Task

python -m venv .venv

On macOS / Linux
source .venv/bin/activate

On Windows (PowerShell)
.venv\Scripts\activate
pip install -r requirements.txt


Make sure `speech.txt` is present in the project root (already included in this repo).

## Running the Q&A System

Ensure Ollama is running and the Mistral model is available, then run:

python main.py


You will see a prompt like:

AmbedkarGPT - Q&A over the provided speech excerpt.
Type your question and press Enter.
Type 'exit' or 'quit' to stop.


Ask any question about the speech, for example:

- "What is the real remedy according to Ambedkar?"
- "Why does he criticize social reform?"

Type `exit` or `quit` to end the session.

## Files

- `main.py` – LangChain RAG pipeline and command-line interface.
- `requirements.txt` – Python dependencies.
- `speech.txt` – Provided Ambedkar excerpt used as the only knowledge source.
- `README.md` – Setup and usage instructions.