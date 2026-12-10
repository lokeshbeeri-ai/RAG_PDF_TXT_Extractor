import io
import re
import os
from functools import lru_cache

import numpy as np
from pypdf import PdfReader
from pypdf.errors import PdfReadError

try:
    from sentence_transformers import SentenceTransformer  # pyright: ignore[reportMissingImports]
except ImportError:
    SentenceTransformer = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
except ImportError:
    TfidfVectorizer = None
    normalize = None

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _is_strict_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


class _NumpyIndexFlatIP:
    """Small inner-product index used when FAISS is not installed."""

    def __init__(self, dimension):
        if not _is_strict_int(dimension):
            raise TypeError("dimension must be an integer.")
        if dimension < 1:
            raise ValueError("dimension must be at least 1.")
        self.dimension = int(dimension)
        self._vectors = np.empty((0, self.dimension), dtype="float32")

    @property
    def ntotal(self):
        return len(self._vectors)

    def add(self, vectors):
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.size == 0:
            return
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"Vectors must have shape (N, {self.dimension}).")
        self._vectors = np.concatenate((self._vectors, vectors), axis=0)

    def search(self, queries, k):
        if not _is_strict_int(k):
            raise TypeError("k must be an integer.")
        if k < 0:
            raise ValueError("k cannot be negative.")

        queries = np.asarray(queries, dtype="float32")
        if queries.ndim == 1:
            queries = queries[np.newaxis, :]
        if queries.ndim != 2 or queries.shape[1] != self.dimension:
            raise ValueError(f"Queries must have shape (M, {self.dimension}).")

        k = min(int(k), self.ntotal)
        if k <= 0 or len(queries) == 0:
            return (
                np.empty((len(queries), 0), dtype="float32"),
                np.empty((len(queries), 0), dtype="int64"),
            )

        similarities = queries @ self._vectors.T
        indices = np.argsort(-similarities, axis=1)[:, :k]
        scores = np.take_along_axis(similarities, indices, axis=1)
        return scores.astype("float32"), indices.astype("int64")


class _TfidfEmbeddingModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts):
        self.vectorizer.fit(texts)
        self._fitted = True

    def encode(
        self,
        texts,
        convert_to_numpy=False,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        del convert_to_numpy, show_progress_bar
        if not self._fitted:
            raise RuntimeError("The TF-IDF embedding model must be fitted first.")
        embeddings = self.vectorizer.transform(texts)
        if normalize_embeddings:
            embeddings = normalize(embeddings)
        return embeddings.astype("float32").toarray()


@lru_cache(maxsize=1)
def get_embedding_model():
    if SentenceTransformer is not None:
        return SentenceTransformer(EMBEDDING_MODEL)
    if TfidfVectorizer is None or normalize is None:
        raise RuntimeError(
            "No embedding backend is available. Install sentence-transformers "
            "or scikit-learn."
        )
    return _TfidfEmbeddingModel()


def _read_file_bytes(uploaded_file):
    if isinstance(uploaded_file, (bytes, bytearray)):
        data = bytes(uploaded_file)
    elif hasattr(uploaded_file, "getvalue"):
        data = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        pos = uploaded_file.tell() if hasattr(uploaded_file, "tell") else None
        data = uploaded_file.read()
        if pos is not None and hasattr(uploaded_file, "seek"):
            uploaded_file.seek(pos)
    else:
        raise TypeError("Unsupported file object: expected bytes or a file-like object.")

    if not data:
        raise ValueError("Uploaded file is empty.")
    return data


def extract_pdf_pages(uploaded_file):
    source_name = getattr(uploaded_file, "name", "uploaded.pdf")
    raw_bytes = _read_file_bytes(uploaded_file)

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            decrypted = reader.decrypt("")
            if decrypted == 0:
                raise ValueError(f"PDF '{source_name}' is password-protected and cannot be read.")
    except PdfReadError as exc:
        raise ValueError(f"Could not parse PDF '{source_name}': {exc}") from exc

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append({
                "text": text,
                "source": source_name,
                "page": page_number,
            })

    return pages


def split_text(text, chunk_size=220, overlap=40):
    if not _is_strict_int(chunk_size):
        raise TypeError("chunk_size must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if not _is_strict_int(overlap):
        raise TypeError("overlap must be an integer.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    if text is None:
        return []

    words = str(text).split()
    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap

    return chunks


def build_vector_store(uploaded_files, chunk_size=220, overlap=40):
    if not uploaded_files:
        raise ValueError("No files provided to build_vector_store.")

    all_chunks = []

    for uploaded_file in uploaded_files:
        pages = extract_pdf_pages(uploaded_file)
        for page in pages:
            chunks = split_text(page["text"], chunk_size=chunk_size, overlap=overlap)
            for chunk in chunks:
                all_chunks.append({
                    "text": chunk,
                    "source": page["source"],
                    "page": page["page"],
                })

    if not all_chunks:
        raise ValueError("No readable text found in PDF files.")

    model = get_embedding_model()
    texts = [item["text"] for item in all_chunks]
    if isinstance(model, _TfidfEmbeddingModel):
        model.fit(texts)

    embeddings = np.atleast_2d(
        model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    ).astype("float32")

    dimension = embeddings.shape[1]
    index = _NumpyIndexFlatIP(dimension)
    index.add(embeddings)

    return index, all_chunks


def _index_size(index):
    if index is None:
        return 0
    if hasattr(index, "ntotal"):
        return int(index.ntotal)
    if hasattr(index, "_vectors"):
        return len(index._vectors)
    return 0


def retrieve_chunks(question, index, chunks, top_k=4):
    if not _is_strict_int(top_k):
        raise TypeError("top_k must be an integer.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not question or not str(question).strip():
        return []
    if not chunks or _index_size(index) == 0:
        return []

    model = get_embedding_model()
    query_vector = np.atleast_2d(
        model.encode(
            [str(question)],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    ).astype("float32")

    scores, indices = index.search(query_vector, min(int(top_k), len(chunks)))
    results = []

    for score, idx in zip(scores[0], indices[0]):
        idx_int = int(idx)
        if 0 <= idx_int < len(chunks):
            item = dict(chunks[idx_int])
            item["score"] = float(score)
            results.append(item)

    return results


if __name__ == "__main__":
    import streamlit as st
    from dotenv import load_dotenv
    from groq import Groq

    load_dotenv()

    st.set_page_config(
        page_title="My RAG Chatbot",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 AI PDF RAG Chatbot")
    st.write("Upload PDF documents and ask questions based on their content.")

    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key:
        try:
            secret_key = st.secrets.get("GROQ_API_KEY", "")
            api_key = str(secret_key).strip() if secret_key else ""
        except Exception:
            api_key = ""

    if not api_key:
        st.error(
            "Groq API key missing. Configure GROQ_API_KEY in your .env file "
            "or in Streamlit secrets."
        )
        st.stop()

    client = Groq(api_key=api_key)

    try:
        model_name = (
            os.getenv("GROQ_MODEL", "").strip()
            or str(st.secrets.get("GROQ_MODEL", "") or "").strip()
            or "openai/gpt-oss-20b"
        )
    except Exception:
        model_name = os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-20b"

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "active_pdf_name" not in st.session_state:
        st.session_state.active_pdf_name = None

    st.header("📁 Upload Your PDF")
    uploaded_file = st.file_uploader("Choose your PDF file", type=["pdf"])

    if uploaded_file is None and st.session_state.active_pdf_name is not None:
        st.session_state.vector_store = None
        st.session_state.chunks = []
        st.session_state.messages = []
        st.session_state.active_pdf_name = None

    if st.button("🚀 Process PDF"):
        if uploaded_file is None:
            st.warning("Please upload a PDF first.")
        else:
            try:
                with st.spinner("Processing PDF..."):
                    index, chunks = build_vector_store([uploaded_file])
                    st.session_state.vector_store = index
                    st.session_state.chunks = chunks
                    st.session_state.messages = []
                    st.session_state.active_pdf_name = getattr(
                        uploaded_file, "name", "uploaded.pdf"
                    )
                st.success(f"PDF processed successfully! {len(chunks)} chunks created.")
            except Exception as error:
                st.error(f"PDF processing failed: {error}")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.vector_store is None or not st.session_state.chunks:
        st.info("Upload your PDF and click Process PDF before asking questions.")
        st.stop()

    st.success(
        f"Your PDF ({st.session_state.active_pdf_name}) is ready. "
        "Ask your questions!"
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📚 Sources used"):
                    for source in message["sources"]:
                        st.caption(source)

    question = st.chat_input("Ask something about your PDF...")

    if question:
        clean_question = question.strip()
        if not clean_question:
            st.warning("Please enter a non-empty question.")
            st.stop()

        st.session_state.messages.append({
            "role": "user",
            "content": clean_question,
        })

        with st.chat_message("user"):
            st.markdown(clean_question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your PDF..."):
                    matches = retrieve_chunks(
                        clean_question,
                        st.session_state.vector_store,
                        st.session_state.chunks,
                        top_k=4,
                    )

                if not matches:
                    answer = "I could not find relevant information in the uploaded PDF."
                    st.markdown(answer)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                    })
                else:
                    context_parts = []
                    sources = []

                    for item in matches:
                        context_parts.append(
                            f"Source: {item['source']}\n"
                            f"Page: {item['page']}\n"
                            f"Content: {item['text']}"
                        )
                        source = f"{item['source']} - Page {item['page']}"
                        if source not in sources:
                            sources.append(source)

                    context = "\n\n---\n\n".join(context_parts)
                    system_prompt = """You are a helpful AI PDF document assistant.

Answer questions using ONLY the supplied document context.

Rules:
1. Do not invent information.
2. If the answer is not in the context, clearly say that you could not find it.
3. Explain answers in simple English.
4. Give detailed answers when necessary.
5. Use the document information accurately."""

                    with st.spinner("Generating answer with Groq AI..."):
                        completion = client.chat.completions.create(
                            model=model_name,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {
                                    "role": "user",
                                    "content": (
                                        f"DOCUMENT CONTEXT:\n{context}\n\n"
                                        f"QUESTION:\n{clean_question}"
                                    ),
                                },
                            ],
                            temperature=0.2,
                            max_completion_tokens=1200,
                        )

                    choices = getattr(completion, "choices", None) or []
                    raw_answer = choices[0].message.content if choices else ""
                    answer = (
                        raw_answer.strip()
                        if raw_answer
                        else "No answer was generated."
                    )

                    st.markdown(answer)
                    with st.expander("📚 Sources used"):
                        for source in sources:
                            st.caption(source)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

            except Exception as error:
                st.error(f"Chatbot error: {error}")