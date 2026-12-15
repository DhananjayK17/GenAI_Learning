import hashlib
import io
import os

import ollama
import streamlit as st
from pypdf import PdfReader

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Insurance Assistant",
    page_icon="🤖",
    layout="wide"
)

# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

MODEL_NAME = "llama3.2:3b"
EMBEDDING_MODEL = "nomic-embed-text"
CHROMA_BASE_DIR = os.path.join("data", "chroma_db_app")


# ============================================================
# 3. SESSION STATE INITIALIZATION
# ============================================================

defaults = {
    "messages": [],
    "page": "Home",
    "pending_prompt": None,
    "theme": "Light",
    "document_pages": [],
    "document_name": None,
    "document_summary": None,
    "document_chat": [],
    "policy_analysis": None,
    "processed_document": None,
    "document_id": None,
    "vector_store": None,
    "uploader_version": 0,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 4. NAVIGATION AND RESET CALLBACKS
# ============================================================

def navigate_to_chat():
    st.session_state.page = "AI Chat"


def navigate_to_documents():
    st.session_state.page = "Documents"


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def reset_document():
    st.session_state.document_pages = []
    st.session_state.document_name = None
    st.session_state.document_summary = None
    st.session_state.document_chat = []
    st.session_state.policy_analysis = None
    st.session_state.processed_document = None
    st.session_state.document_id = None
    st.session_state.vector_store = None
    st.session_state.uploader_version += 1


def set_suggested_prompt(prompt):
    st.session_state.pending_prompt = prompt
    st.session_state.page = "AI Chat"


# ============================================================
# 5. AI MODEL FUNCTION
# ============================================================

def ask_ollama(prompt, system_instruction=None):
    messages = []

    if system_instruction:
        messages.append({
            "role": "system",
            "content": system_instruction
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    response = ollama.chat(
        model=MODEL_NAME,
        messages=messages
    )

    return response["message"]["content"]


# ============================================================
# 6. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(uploaded_file):
    pdf_reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages = []

    for page_number, page in enumerate(pdf_reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({
            "page": page_number,
            "text": text
        })

    return pages


# ============================================================
# 7. RAG DOCUMENT PROCESSING AND VECTOR DATABASE
# ============================================================

def create_vector_database(pages, document_bytes):
    """Create or load a persistent ChromaDB for this exact PDF."""

    document_id = hashlib.sha256(document_bytes).hexdigest()
    database_path = os.path.join(CHROMA_BASE_DIR, document_id)
    collection_name = "insurance_policy"

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # Reuse an existing persistent database if it already has data.
    if os.path.isdir(database_path):
        existing_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=database_path
        )
        if existing_store._collection.count() > 0:
            return existing_store, document_id

    # Convert non-empty PDF pages into LangChain Documents.
    documents = [
        Document(
            page_content=page["text"],
            metadata={
                "page": page["page"],
            }
        )
        for page in pages
        if page["text"].strip()
    ]

    if not documents:
        raise ValueError(
            "No selectable text was found in this PDF. "
            "Scanned PDFs require OCR, which is not implemented yet."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks could be created from this PDF.")

    os.makedirs(database_path, exist_ok=True)

    # Stable IDs prevent duplicate chunks when the same PDF is processed again.
    chunk_ids = [
        hashlib.sha256(
            f"{document_id}:{index}:{chunk.page_content}".encode("utf-8")
        ).hexdigest()
        for index, chunk in enumerate(chunks)
    ]

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=chunk_ids,
        collection_name=collection_name,
        persist_directory=database_path
    )

    return vector_store, document_id


# ============================================================
# 8. RAG DOCUMENT RETRIEVAL
# ============================================================

def get_rag_context(vector_store, question, top_k=4):
    """
    Retrieve relevant PDF chunks and return:
    1. Context for the LLM.
    2. Source pages and text snippets for display in Streamlit.
    """
    if vector_store is None:
        return "", []

    relevant_chunks = vector_store.similarity_search(
        question,
        k=top_k
    )

    context_parts = []
    sources_by_page = {}

    for doc in relevant_chunks:
        page_number = doc.metadata.get("page", "Unknown")
        page_key = str(page_number)

        context_parts.append(
            f"--- PAGE {page_number} ---\\n{doc.page_content}"
        )

        if page_key not in sources_by_page:
            sources_by_page[page_key] = {
                "page": page_number,
                "snippets": []
            }

        if doc.page_content not in sources_by_page[page_key]["snippets"]:
            sources_by_page[page_key]["snippets"].append(doc.page_content)

    source_pages = list(sources_by_page.values())

    return "\\n\\n".join(context_parts), source_pages


def display_retrieved_sources(sources):
    """Display the PDF pages and retrieved text passages used for an answer."""
    if not sources:
        st.caption("No supporting source passages were retrieved.")
        return

    with st.expander("📚 View retrieved source pages", expanded=False):
        st.caption(
            "These passages were retrieved from your uploaded PDF "
            "and supplied to the AI when generating the answer."
        )

        for source in sources:
            st.markdown(f"**📄 Page {source['page']}**")
            for snippet in source["snippets"]:
                st.write(snippet)
            st.divider()


# ============================================================
# 9. THEME CONFIGURATION
# ============================================================

if st.session_state.theme == "Dark":
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #111827;
            color: white;
        }
        [data-testid="stSidebar"] {
            background-color: #1f2937;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
else:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f8fafc;
        }
        [data-testid="stSidebar"] {
            background-color: #eef2ff;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 10. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.title("🤖 AI Assistant")
    st.caption("Powered by Ollama + Llama 3.2")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Home", "AI Chat", "Documents", "Settings"],
        key="page"
    )

    st.divider()
    st.subheader("Model Information")
    st.success("🟢 Local AI Model")
    st.write(f"Model: `{MODEL_NAME}`")
    st.write("Provider: Ollama")
    st.write("API Cost: Free for local inference")
    st.divider()

    st.button(
        "🧹 Clear Chat",
        use_container_width=True,
        on_click=clear_chat
    )

    st.caption("GenAI Learning Project")


# ============================================================
# 11. HOME PAGE
# ============================================================

if page == "Home":
    st.title("🤖 AI Insurance Assistant")
    st.subheader("Welcome to Your Personal AI Assistant")

    st.write(
        """
        This application demonstrates how Generative AI can
        understand questions, analyse insurance documents,
        and generate meaningful responses.
        """
    )

    st.divider()
    st.subheader("🚀 What can you do?")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 💬 AI Chat")
        st.write("Ask questions and interact with your local AI model.")
        st.button(
            "Start Chatting →",
            key="home_chat",
            use_container_width=True,
            on_click=navigate_to_chat
        )

    with col2:
        st.markdown("### 📁 Document Assistant")
        st.write("Upload an insurance PDF and explore its contents.")
        st.button(
            "Explore Documents →",
            key="home_documents",
            use_container_width=True,
            on_click=navigate_to_documents
        )

    st.divider()
    st.subheader("💡 Try These Questions")

    suggestions = [
        "What is Generative AI?",
        "Explain Machine Learning with an example.",
        "What is an AI Agent?",
        "How does an insurance policy work?"
    ]

    for i, suggestion in enumerate(suggestions):
        st.button(
            suggestion,
            key=f"suggestion_{i}",
            use_container_width=True,
            on_click=set_suggested_prompt,
            args=(suggestion,)
        )

    st.divider()
    st.info(
        "This is a locally running GenAI application. "
        "Your questions are processed using Ollama on your laptop."
    )


# ============================================================
# 12. AI CHAT PAGE
# ============================================================

elif page == "AI Chat":
    st.title("💬 AI Chat")
    st.caption("Ask anything. Your assistant is powered by Llama 3.2.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask me anything...")

    if st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("AI is thinking..."):
                try:
                    response = ollama.chat(
                        model=MODEL_NAME,
                        messages=st.session_state.messages
                    )
                    answer = response["message"]["content"]
                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Unable to connect to Ollama: {e}")
                    st.info(
                        "Check whether Ollama is running and "
                        "the model is installed."
                    )


# ============================================================
# 13. DOCUMENT ASSISTANT PAGE
# ============================================================

elif page == "Documents":
    st.title("📁 AI Document Assistant")

    st.write(
        """
        Upload an insurance policy PDF. The application extracts
        its text, creates a persistent vector database, and uses
        RAG to answer questions about the document.
        """
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Insurance Policy PDF",
        type=["pdf"],
        key=f"insurance_pdf_{st.session_state.uploader_version}"
    )

    if uploaded_file is not None:
        current_document = uploaded_file.name
        document_bytes = uploaded_file.getvalue()
        current_document_id = hashlib.sha256(document_bytes).hexdigest()

        # Process only when the uploaded PDF content changes
        # or when the active vector store is not loaded.
        if (
            st.session_state.document_id != current_document_id
            or st.session_state.vector_store is None
        ):
            try:
                with st.spinner(
                    "Processing PDF and creating/loading vector database..."
                ):
                    pages = extract_pdf_text(uploaded_file)

                    vector_store, document_id = create_vector_database(
                        pages,
                        document_bytes
                    )

                    st.session_state.document_pages = pages
                    st.session_state.document_name = current_document
                    st.session_state.document_id = document_id
                    st.session_state.vector_store = vector_store
                    st.session_state.document_summary = None
                    st.session_state.document_chat = []
                    st.session_state.policy_analysis = None
                    st.session_state.processed_document = current_document

                st.success(
                    "PDF processed and vector database is ready!"
                )

            except Exception as e:
                st.error(f"PDF processing failed: {e}")

        pages = st.session_state.document_pages

        if pages:
            full_text = "\n".join(
                page["text"] for page in pages
            )
            word_count = len(full_text.split())

            st.success(f"Selected document: {current_document}")

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Pages", len(pages))
            col2.metric("Total Words", word_count)
            col3.metric(
                "Text Extraction",
                "Complete" if word_count > 0 else "No text found"
            )

            if word_count == 0:
                st.warning(
                    "No selectable text was found. This may be a scanned PDF. "
                    "OCR is not implemented in this version."
                )

            st.divider()

            with st.expander("📄 View Extracted PDF Text"):
                for page_data in pages:
                    st.markdown(f"**Page {page_data['page']}**")
                    st.write(page_data["text"] or "No text found.")
                    st.divider()

            # DOCUMENT SUMMARY
            st.subheader("📝 Document Summary")

            if st.button("Generate AI Summary", key="generate_summary"):
                with st.spinner("Generating summary..."):
                    try:
                        summary_text = full_text[:12000]
                        prompt = f"""
Summarise the following insurance document.

Explain:
1. What is this document about?
2. Important benefits.
3. Important conditions.
4. Major exclusions.
5. Important points customers should know.

If a point is not present in the supplied text, say it is not specified.
Do not invent policy details.

Document:
{summary_text}
"""
                        st.session_state.document_summary = ask_ollama(prompt)
                    except Exception as e:
                        st.error(f"Summary generation failed: {e}")

            if st.session_state.document_summary:
                st.markdown(st.session_state.document_summary)

            st.divider()

            # POLICY ANALYSIS
            st.subheader("🔍 Insurance Policy Analysis")

            if st.button("Analyse Insurance Policy", key="analyse_policy"):
                with st.spinner("Analysing insurance policy..."):
                    try:
                        policy_text = full_text[:12000]
                        prompt = f"""
Analyse the following insurance policy.

Extract information under these headings:
1. Policy Name
2. Sum Insured
3. Policy Coverage
4. Room Rent Limits
5. Pre-existing Disease Waiting Period
6. Specific Disease Waiting Period
7. Maternity Benefits
8. Co-payment
9. Deductibles
10. Exclusions
11. Claim Conditions
12. Important Restrictions

If information is unavailable, clearly mention
"Not specified in the provided text".
Do not assume or invent policy details.

INSURANCE DOCUMENT:
{policy_text}
"""
                        st.session_state.policy_analysis = ask_ollama(prompt)
                    except Exception as e:
                        st.error(f"Policy analysis failed: {e}")

            if st.session_state.policy_analysis:
                st.markdown(st.session_state.policy_analysis)

            st.divider()

            # DOCUMENT QUESTION AND ANSWER USING RAG
            st.subheader("💬 Ask Questions About Your Document")
            st.caption(
                "Questions are answered using relevant chunks retrieved "
                "from your policy's vector database."
            )

            for message in st.session_state.document_chat:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

                    # Show source pages again when Streamlit reruns.
                    if message["role"] == "assistant" and message.get("sources"):
                        display_retrieved_sources(message["sources"])

            document_question = st.chat_input(
                "Ask something about this insurance policy...",
                key="document_question"
            )

            if document_question:
                st.session_state.document_chat.append({
                    "role": "user",
                    "content": document_question
                })

                with st.chat_message("user"):
                    st.markdown(document_question)

                with st.chat_message("assistant"):
                    with st.spinner("Searching policy and generating answer..."):
                        try:
                            context, retrieved_sources = get_rag_context(
                                st.session_state.vector_store,
                                document_question,
                                top_k=4
                            )

                            if not context:
                                answer = (
                                    "I could not find relevant information "
                                    "in the uploaded policy."
                                )
                            else:
                                system_instruction = """
You are an AI Insurance Policy Assistant.

Answer using only the supplied insurance document context.

Rules:
1. Do not invent insurance policy details.
2. If information is unavailable, say so.
3. Explain insurance terminology simply.
4. Mention relevant page numbers shown in the context.
5. Clearly distinguish coverage and exclusions.
6. Do not make final insurance claim decisions.
7. If the context does not answer the question, say so.
"""
                                prompt = f"""
USER QUESTION:
{document_question}

RELEVANT DOCUMENT CONTEXT:
{context}

Answer the user's question based only on the supplied context.
"""
                                answer = ask_ollama(
                                    prompt,
                                    system_instruction
                                )

                            st.markdown(answer)

                            # Display the exact PDF pages/passages retrieved by ChromaDB.
                            display_retrieved_sources(retrieved_sources)

                            st.session_state.document_chat.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": retrieved_sources
                            })

                        except Exception as e:
                            st.error(f"Document question failed: {e}")

            st.divider()

            st.button(
                "🗑️ Remove Uploaded Document",
                key="remove_document",
                on_click=reset_document
            )

    else:
        st.info("Please upload an insurance policy PDF to get started.")


# ============================================================
# 14. SETTINGS PAGE
# ============================================================

elif page == "Settings":
    st.title("⚙️ Settings")
    st.subheader("Application Settings")
    st.write("Customise your AI Assistant.")
    st.divider()

    st.subheader("🎨 Appearance")

    theme = st.selectbox(
        "Choose Theme",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1,
        key="theme_selector"
    )

    if theme != st.session_state.theme:
        st.session_state.theme = theme
        st.rerun()

    st.divider()
    st.subheader("🤖 AI Model Configuration")
    st.write(f"Model: `{MODEL_NAME}`")
    st.write(f"Embedding Model: `{EMBEDDING_MODEL}`")
    st.write("AI Provider: Ollama")
    st.write("Model Type: Local Large Language Model")
    st.write("Application Framework: Streamlit")

    st.divider()
    st.subheader("ℹ️ About This Project")

    st.write(
        """
        AI Insurance Assistant is a GenAI learning project.

        Technologies used:
        - Python
        - Streamlit
        - Ollama
        - Llama 3.2
        - Nomic Embed Text
        - LangChain
        - ChromaDB
        - PyPDF

        The objective is to understand how Generative AI applications
        are developed and how AI can help users understand insurance documents.
        """
    )

    st.divider()
    st.caption("Developed as part of the GenAI Learning Project.")
