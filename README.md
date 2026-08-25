# AI-Powered Test Case Generator (RAG)

A Retrieval-Augmented Generation (RAG) tool that reads a software requirements
document and automatically generates structured test cases — positive,
negative, and edge-case scenarios — using a free, open-source LLM.

Built to bridge QA/testing workflows with practical GenAI application: instead
of manually writing every test case from a requirements doc, this tool
retrieves the relevant requirement text and asks an LLM to draft test cases
grounded in that exact context (reducing hallucination compared to asking an
LLM cold, with no source material).

## How it works

1. **Load & chunk** — a `.txt`, `.md`, or `.pdf` requirements document is
   split into overlapping text chunks.
2. **Embed & index** — each chunk is embedded locally using
   `sentence-transformers` (`all-MiniLM-L6-v2`) and stored in a FAISS index.
   This step is fully local and free — no API calls, no cost.
3. **Retrieve** — given a feature name (e.g. "User Login"), the tool
   retrieves the most relevant chunks from the requirements doc.
4. **Generate** — the retrieved context is passed to a free hosted LLM via
   the **Hugging Face Inference API**, prompted to produce structured test
   cases (ID, title, preconditions, steps, expected result, type).

## Tech Stack

- Python 3.10+
- `sentence-transformers` — local embeddings (free, no API key)
- `faiss-cpu` — vector similarity search
- Hugging Face Inference API — free-tier hosted LLM (`Mistral-7B-Instruct`)
- `streamlit` — simple web UI
- `pypdf` — PDF text extraction

## Setup

```bash
git clone https://github.com/<your-username>/ai-test-case-generator.git
cd ai-test-case-generator
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Get a **free** Hugging Face account and access token at
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens),
then:

```bash
cp .env.example .env
# edit .env and paste your token into HF_API_TOKEN
```

## Usage

### Command line

```bash
python main.py --file sample_docs/requirements.txt --feature "User Login"
```

### Web UI

```bash
streamlit run app.py
```

Then upload `sample_docs/requirements.txt` (included in this repo) and enter
a feature name like `Shopping Cart` or `User Login` to see it generate test
cases live.

## Project Structure

```
ai-test-case-generator/
├── src/
│   ├── config.py           → settings, model names, env vars
│   ├── document_loader.py  → file reading + chunking
│   ├── vector_store.py     → local embeddings + FAISS index
│   └── llm_client.py       → Hugging Face Inference API calls
├── sample_docs/
│   └── requirements.txt    → sample requirements doc for demo purposes
├── main.py                 → CLI entry point
├── app.py                  → Streamlit web UI
├── requirements.txt        → Python dependencies
└── .env.example
```

## Notes

- The free Hugging Face Inference API can have a "cold start" delay
  (~20 seconds) if the model hasn't been used recently — this is normal and
  the tool will tell you if that happens.
- This is a learning/portfolio project demonstrating RAG architecture, not a
  production test-generation tool — always review AI-generated test cases
  before relying on them.
