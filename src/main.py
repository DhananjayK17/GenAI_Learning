import ollama

# Step 1: Define the AI model
model_name = "llama3.2:3b"

# Step 2: Ask a question
question = "Explain Generative AI in simple language with a real-life example."

# Step 3: Send question to Ollama
response = ollama.chat(
    model=model_name,
    messages=[
        {
            "role": "user",
            "content": question
        }
    ]
)

# Step 4: Display AI response
print("\nAI RESPONSE:")
print(response["message"]["content"])