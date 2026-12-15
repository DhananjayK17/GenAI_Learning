# GenAI Learning - AI Insurance Assistant

## Project Overview

This repository documents my journey of learning Generative AI and developing practical AI applications using Python.

The primary project is an AI-powered Insurance Policy Assistant that uses Retrieval-Augmented Generation (RAG) to answer questions from insurance policy documents.

## Project Objective

To understand and implement the end-to-end development lifecycle of Generative AI applications, including:

- Large Language Models (LLMs)
- Prompt Engineering
- Text Embeddings
- Document Chunking
- Vector Databases
- Retrieval-Augmented Generation (RAG)
- AI Application Development
- Testing and Deployment

## Current Application: AI Insurance Assistant

The application allows users to:

- Interact with an AI chatbot.
- Upload insurance policy PDF documents.
- Extract and process PDF content.
- Generate document summaries.
- Analyse insurance policy information.
- Ask questions about uploaded documents.
- Retrieve relevant document passages using semantic search.
- View retrieved source passages and page references.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Web application interface |
| Ollama | Running local AI models |
| Llama 3.2 | Language model |
| Nomic Embed Text | Text embedding model |
| LangChain | LLM and RAG orchestration |
| ChromaDB | Vector database |
| PyPDF | PDF document processing |
| Jupyter Notebook | Learning and experimentation |
| Git and GitHub | Version control and source code management |

## RAG Architecture

The application follows a Retrieval-Augmented Generation architecture.

1. User uploads an insurance policy PDF.
2. PDF content is extracted.
3. Extracted text is divided into smaller chunks.
4. Embeddings are generated for each chunk.
5. Embeddings are stored in ChromaDB.
6. User submits a question.
7. Relevant document chunks are retrieved using semantic similarity search.
8. Retrieved information is passed to the LLM.
9. The LLM generates an answer using the retrieved context.
10. Relevant source passages and page references are displayed.

## Project Structure

```text
GenAI_Learning/
|
|-- notebooks/
|   |-- First_Notebook.ipynb
|
|-- src/
|   |-- app.py
|   |-- main.py
|   |-- test_embeddings.py
|   |-- test_chunks.py
|   |-- test_chromadb.py
|   |-- test_pdf_rag.py
|   |-- test_load_chromadb.py
|
|-- data/
|   |-- insurance_policies/
|   |-- chroma_db/
|   |-- chroma_db_rag/
|   |-- chroma_db_app/
|
|-- postman/
|
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Development Environment

- Operating System: Windows 11
- Code Editor: Visual Studio Code
- Programming Language: Python
- Virtual Environment: `.venv`
- Local AI Runtime: Ollama

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/DhananjayK17/GenAI_Learning.git
cd GenAI_Learning
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install and configure Ollama

Install Ollama and download the required models:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Ensure the Ollama service is running.

### 6. Run the application

```bash
streamlit run src/app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

## Future Learning Roadmap

- Build an AI Agent application.
- Integrate external APIs.
- Explore FastAPI for backend development.
- Learn system design for AI applications.
- Deploy applications to cloud platforms.
- Explore production-ready RAG architectures.

## Learning Goal

Build, test and deploy practical Generative AI applications while developing a strong understanding of AI engineering and application architecture.