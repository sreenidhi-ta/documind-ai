# DocuMind AI — PDF RAG Knowledge Base

DocuMind AI lets you upload research papers, manuals, reports, and company PDFs, then ask questions in natural language. It retrieves relevant passages with **ChromaDB**, uses **LangChain + OpenAI** to generate grounded answers, and displays source file names and page numbers.

## Features

- Upload and index multiple PDF documents.
- Extract PDF text page by page and retain page metadata.
- Split text into overlapping chunks for retrieval.
- Vector search using ChromaDB and OpenAI embeddings.
- Grounded answers with source tags and page-level references.
- Streamlit chat interface.
- API key supplied through Streamlit secrets or the sidebar.
- Uploaded documents and vector indexes are session-local; PDFs are not stored in this GitHub repository.

## Tech stack

Python 3.11 · Streamlit · LangChain · ChromaDB · OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) · PyPDF

## Run locally

```bash
git clone https://github.com/sreenidhi-ta/documind-ai.git
cd documind-ai
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Paste your OpenAI API key in the sidebar, upload PDFs, and select **Build / refresh knowledge base**.

## Deploy on Streamlit Community Cloud

1. Push this project to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Select **Create app** and choose repository `sreenidhi-ta/documind-ai`, branch `main`, and main file `app.py`.
4. Under **Advanced settings → Secrets**, add:

   ```toml
   OPENAI_API_KEY = "your-real-openai-api-key"
   ```

5. Deploy. Streamlit installs dependencies from `requirements.txt`.

Never commit your real API key or `.streamlit/secrets.toml` to GitHub.

## Architecture

1. **Ingestion:** Streamlit receives PDF uploads; PyPDF extracts text page by page.
2. **Chunking:** LangChain splits text into overlapping chunks while retaining file and page metadata.
3. **Embedding + indexing:** OpenAI creates embeddings; ChromaDB stores vectors for the current app session.
4. **Retrieval:** The question retrieves the five most relevant chunks.
5. **Generation:** The LLM is instructed to answer only from retrieved excerpts and cite source tags.
6. **References:** The UI lists source PDF names and page numbers.

## Limitations and next steps

- OpenAI API usage is billed separately.
- The Chroma index is kept in the active Streamlit session. If the app restarts or the session expires, upload and index PDFs again.
- Scanned/image-only PDFs need OCR; this version expects selectable PDF text.
- For production multi-user use, add authentication, persistent storage, upload limits, tenant isolation, and monitoring.

## Project structure

```text
documind-ai/
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```
