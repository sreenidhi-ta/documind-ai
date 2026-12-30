import hashlib
import os
import tempfile
import uuid
from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")
st.title("📚 DocuMind AI")
st.caption("Ask questions across your PDFs. Answers are grounded in retrieved passages and include page-level sources.")

DEFAULT_MODEL = "gpt-4o-mini"
TOP_K = 5


def get_api_key():
    try:
        secret = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        secret = ""
    return secret or os.getenv("OPENAI_API_KEY", "")


def read_uploaded_pdfs(uploaded_files):
    documents = []
    for uploaded_file in uploaded_files:
        if Path(uploaded_file.name).suffix.lower() != ".pdf":
            st.warning(f"Skipped {uploaded_file.name}: only PDF files are supported.")
            continue
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name
        try:
            pages = PyPDFLoader(temp_path).load()
            for page in pages:
                page.metadata["source"] = uploaded_file.name
                page.metadata["page"] = int(page.metadata.get("page", 0))
            documents.extend(pages)
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass
    return documents


def build_vector_store(uploaded_files, api_key):
    raw_docs = read_uploaded_pdfs(uploaded_files)
    if not raw_docs:
        raise ValueError("No readable PDF pages were found. Check that your PDFs contain selectable text.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=True
    )
    chunks = splitter.split_documents(raw_docs)
    if not chunks:
        raise ValueError("The PDFs did not contain any text to index.")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"documind_{uuid.uuid4().hex}",
    )
    return store, len(raw_docs), len(chunks)


def answer_question(question, vector_store, api_key, model_name):
    matches = vector_store.similarity_search(question, k=TOP_K)
    if not matches:
        return "I couldn't find relevant information in the uploaded documents.", []

    context_parts = []
    for index, doc in enumerate(matches, start=1):
        source = Path(str(doc.metadata.get("source", "Unknown PDF"))).name
        page = int(doc.metadata.get("page", 0)) + 1
        context_parts.append(f"[S{index}] File: {source} | Page: {page}\n{doc.page_content}")
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are DocuMind AI, a careful document question-answering assistant.
Answer the user's question using ONLY the supplied document excerpts.
- If the excerpts do not contain the answer, say: "I couldn't find that information in the uploaded documents."
- Do not use outside knowledge to fill gaps.
- Cite factual claims with source tags exactly like [S1] or [S2].
- Do not invent citations, page numbers, quotations, or facts.
- Explain clearly and use concise bullet points when useful.

DOCUMENT EXCERPTS:
{context}

USER QUESTION:
{question}

GROUNDED ANSWER:"""

    llm = ChatOpenAI(model=model_name, temperature=0, api_key=api_key)
    response = llm.invoke(prompt)
    return response.content, matches


with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "OpenAI API key", value=get_api_key(), type="password",
        help="Alternatively, add OPENAI_API_KEY to Streamlit secrets.",
    )
    model_name = st.selectbox("Chat model", [DEFAULT_MODEL, "gpt-4o"], index=0)
    st.divider()
    st.subheader("Upload knowledge")
    uploaded_files = st.file_uploader(
        "Choose PDF documents", type=["pdf"], accept_multiple_files=True,
        help="Upload research papers, manuals, reports, or company documents.",
    )
    index_button = st.button("Build / refresh knowledge base", type="primary", use_container_width=True)
    st.caption("Your PDFs are processed in the app session and are not committed to GitHub.")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if index_button:
    if not api_key:
        st.error("Add your OpenAI API key in the sidebar or Streamlit secrets first.")
    elif not uploaded_files:
        st.error("Upload at least one PDF before building the knowledge base.")
    else:
        fingerprint = hashlib.sha256(
            b"".join(f.name.encode("utf-8") + f.getvalue() for f in uploaded_files)
        ).hexdigest()
        with st.spinner("Reading PDFs, splitting text, and creating embeddings..."):
            try:
                store, page_count, chunk_count = build_vector_store(uploaded_files, api_key)
                st.session_state.vector_store = store
                st.session_state.file_fingerprint = fingerprint
                st.session_state.chat_history = []
                st.session_state.index_stats = (len(uploaded_files), page_count, chunk_count)
                st.success(
                    f"Knowledge base ready: {len(uploaded_files)} PDF(s), "
                    f"{page_count} page(s), {chunk_count} chunks."
                )
            except Exception as exc:
                st.error(f"Could not build the knowledge base: {exc}")

if st.session_state.vector_store is not None:
    stats = st.session_state.get("index_stats", (0, 0, 0))
    st.success(f"Indexed {stats[0]} PDF(s) · {stats[1]} page(s) · {stats[2]} searchable chunks")
else:
    st.info("Add your OpenAI API key and upload PDFs in the sidebar, then build the knowledge base.")

st.divider()
st.subheader("Chat with your documents")

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("sources"):
            with st.expander("Sources used"):
                for source in item["sources"]:
                    st.markdown(f"**{source['tag']} — {source['file']}**, page {source['page']}")
                    st.caption(source["preview"])

question = st.chat_input("Ask something about your uploaded PDFs...")
if question:
    if st.session_state.vector_store is None:
        st.warning("Build the knowledge base before asking a question.")
    elif not api_key:
        st.error("Your OpenAI API key is missing. Add it in the sidebar.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching your documents..."):
                try:
                    answer, retrieved_docs = answer_question(
                        question, st.session_state.vector_store, api_key, model_name
                    )
                    st.markdown(answer)
                    sources, seen = [], set()
                    for index, doc in enumerate(retrieved_docs, start=1):
                        file_name = Path(str(doc.metadata.get("source", "Unknown PDF"))).name
                        page_number = int(doc.metadata.get("page", 0)) + 1
                        key = (file_name, page_number)
                        if key in seen:
                            continue
                        seen.add(key)
                        sources.append({
                            "tag": f"[S{index}]", "file": file_name, "page": page_number,
                            "preview": doc.page_content[:350].replace("\n", " ") + "...",
                        })
                    if sources:
                        with st.expander("Sources used"):
                            for source in sources:
                                st.markdown(f"**{source['tag']} — {source['file']}**, page {source['page']}")
                                st.caption(source["preview"])
                    st.session_state.chat_history.append({
                        "role": "assistant", "content": answer, "sources": sources
                    })
                except Exception as exc:
                    st.error(f"Something went wrong while answering: {exc}")
