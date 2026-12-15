# Document-Based RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers user questions based only on the content of a PDF document.

## Features

- PDF document processing
- Page-wise text extraction
- Text chunking with overlap
- Semantic search using Sentence Transformers
- Cosine similarity for document retrieval
- Relevance threshold filtering
- Retrieval of multiple relevant chunks
- Local LLM response generation using Ollama
- Context-based responses to reduce hallucinations
- Follow-up question support using conversation history
- Chat history management
- Source page references
- Reset command to clear conversation history
- Empty input handling
- Error handling for PDF loading, embeddings, retrieval, and Ollama connection

## Technologies Used

- Python
- PyPDF
- Sentence Transformers
- Scikit-learn
- Ollama
- Llama 3.2

## How It Works

1. The PDF document is loaded and processed page by page.
2. Text is split into smaller chunks with overlap.
3. Each chunk is converted into an embedding using a Sentence Transformer model.
4. The user's question is also converted into an embedding.
5. Cosine similarity is used to find the most relevant document chunks.
6. Relevant chunks are passed to a local LLM as context.
7. The LLM generates an answer based only on the retrieved context.
8. The chatbot displays the source page numbers used for the answer.

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd rag_chatbot
```

Create a virtual environment:

```bash
python -m venv venv
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Make sure Ollama is installed and download the required model:

```bash
ollama pull llama3.2:1b
```

## Usage

Run the chatbot:

```bash
python chatbot.py
```

Type your question and press Enter.

## Commands

```text
reset  - Clear conversation history
exit   - Close the chatbot
```

## Project Structure

```text
rag_chatbot/
│
├── chatbot.py
├── RAG_training.pdf
├── requirements.txt
├── .gitignore
└── README.md
```
