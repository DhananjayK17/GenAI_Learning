from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# STEP 1: Connect to embedding model

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# STEP 2: Create sample insurance policy documents

documents = [
    Document(
        page_content="Hospitalisation expenses are covered up to Rs. 5 lakh.",
        metadata={"topic": "Hospitalisation", "page": 1}
    ),

    Document(
        page_content="Pre-existing diseases are covered after a waiting period of 36 months.",
        metadata={"topic": "Waiting Period", "page": 2}
    ),

    Document(
        page_content="Maternity expenses are covered after a waiting period of 24 months.",
        metadata={"topic": "Maternity", "page": 3}
    ),

    Document(
        page_content="Cosmetic treatments are excluded from this insurance policy.",
        metadata={"topic": "Exclusions", "page": 4}
    )
]

# STEP 3: Create ChromaDB vector database

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="insurance_policy",
    persist_directory="data/chroma_db"
)

print("Documents successfully stored in ChromaDB!")

# STEP 4: Ask a question

question = "How much hospitalisation coverage is available?"

# STEP 5: Search for relevant information

results = vector_store.similarity_search(
    question,
    k=2
)

# STEP 6: Display search results

print("\nUSER QUESTION:")
print(question)

print("\nRELEVANT INFORMATION:")

for result in results:

    print("\nDocument:", result.page_content)

    print("Metadata:", result.metadata)

print("\nTotal documents stored:", vector_store._collection.count())
