from langchain_ollama import OllamaEmbeddings

# Step 1: Connect to the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Step 2: Sample insurance document
text = "Hospitalisation expenses are covered up to Rs. 5 lakh."

# Step 3: Convert text into embeddings
vector = embeddings.embed_query(text)

# Step 4: Display results
print("Original Text:")
print(text)

print("\nEmbedding Vector:")
print(vector)

print("\nTotal Dimensions:")
print(len(vector))

print("\nFirst 5 Numbers:")
print(vector[:5])