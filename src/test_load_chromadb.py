from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Load the embedding model
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Load the existing ChromaDB
vector_store = Chroma(
    collection_name="insurance_rag_test",
    embedding_function=embeddings,
    persist_directory="data/chroma_db_rag"
)

# Ask a question
question = input("Ask a question about your insurance policy: ")

# Search for relevant information
results = vector_store.similarity_search(question, k=4)

from langchain_ollama import ChatOllama

# Initialize Llama model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Combine retrieved information
context = "\n\n".join(
    [doc.page_content for doc in results]
)

# Create prompt
prompt = f"""
You are an AI Insurance Assistant.

Answer the question using ONLY the provided insurance policy information.

If the answer is not available, clearly say:
"The information is not available in the policy document."

Insurance Policy Information:
{context}

Question:
{question}
"""

# Generate AI answer
response = llm.invoke(prompt)

print("\nAI GENERATED ANSWER:\n")
print(response.content)

# Display results
print("\nRELEVANT INFORMATION FROM DATABASE\n")

for i, doc in enumerate(results, 1):
    print(f"\nResult {i}:")
    print(doc.page_content)