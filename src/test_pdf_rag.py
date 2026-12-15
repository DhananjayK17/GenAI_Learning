import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma


# ==================================================
# STEP 1: LOAD INSURANCE PDF
# ==================================================

pdf_path = input("Enter your insurance PDF file path: ")

if not os.path.exists(pdf_path):
    print("Error: PDF file not found.")
    exit()

print("\nLoading PDF...")

loader = PyPDFLoader(pdf_path)

documents = loader.load()

print("Total PDF pages:", len(documents))


# ==================================================
# STEP 2: SPLIT PDF INTO SMALLER CHUNKS
# ==================================================

print("\nSplitting document into chunks...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))


# ==================================================
# STEP 3: CREATE EMBEDDINGS
# ==================================================

print("\nConnecting to embedding model...")

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# ==================================================
# STEP 4: STORE EMBEDDINGS IN CHROMADB
# ==================================================

print("\nStoring document chunks in ChromaDB...")

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="insurance_rag_test",
    persist_directory="data/chroma_db_rag"
)

print("Document successfully stored in ChromaDB!")


# ==================================================
# STEP 5: ACCEPT USER QUESTION
# ==================================================

question = input(
    "\nAsk a question about your insurance policy: "
)


# ==================================================
# STEP 6: RETRIEVE RELEVANT INFORMATION
# ==================================================

print("\nSearching for relevant information...")

relevant_chunks = vector_store.similarity_search(
    question,
    k=4
)

context = "\n\n".join(
    [
        f"Page {doc.metadata.get('page', 'Unknown') + 1}:\n"
        f"{doc.page_content}"
        for doc in relevant_chunks
    ]
)


# ==================================================
# STEP 7: GENERATE ANSWER USING LLAMA 3.2
# ==================================================

print("\nGenerating AI answer...")

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

prompt = f"""
You are an AI Insurance Policy Assistant.

Answer the customer's question using only the
insurance policy information provided below.

Rules:
1. Do not invent policy information.
2. If information is unavailable, say so.
3. Explain insurance terms in simple language.
4. Mention relevant page numbers where available.
5. Clearly distinguish coverage from exclusions.

INSURANCE POLICY INFORMATION:

{context}

CUSTOMER QUESTION:

{question}

ANSWER:
"""

response = llm.invoke(prompt)


# ==================================================
# STEP 8: DISPLAY FINAL ANSWER
# ==================================================

print("\n========================================")
print("             AI ANSWER")
print("========================================")

print(response.content)

print("\n========================================")
print("RAG PIPELINE COMPLETED SUCCESSFULLY!")
print("========================================")