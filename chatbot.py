
import re
import hashlib
from pathlib import Path

from pypdf import PdfReader
from docx import Document

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

import chromadb
from rank_bm25 import BM25Okapi

import ollama


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2:1b"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

VECTOR_TOP_K = 8
BM25_TOP_K = 8
FINAL_TOP_K = 4

VECTOR_WEIGHT = 0.65
BM25_WEIGHT = 0.35

HISTORY_LIMIT = 10
DEBUG_MODE = False

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

DB_PATH = "./chroma_db"
COLLECTION_NAME = "document_rag"


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    text = text.replace("\x00", "")

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# DOCUMENT LOADERS
# ============================================================

def load_pdf(file_path):

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text() or ""

        page_text = clean_text(page_text)

        if page_text:

            documents.append({
                "text": page_text,
                "source": str(file_path),
                "page": page_number,
                "paragraph": None
            })

    return documents


def load_docx(file_path):

    document = Document(file_path)

    documents = []

    for paragraph_number, paragraph in enumerate(
        document.paragraphs, start=1
    ):

        paragraph_text = clean_text(paragraph.text)

        if paragraph_text:

            documents.append({
                "text": paragraph_text,
                "source": str(file_path),
                "page": None,
                "paragraph": paragraph_number
            })

    return documents


def load_txt(file_path):

    documents = []

    with open(file_path, "r", encoding="utf-8") as file:

        text = file.read()

    text = clean_text(text)

    if text:

        documents.append({
            "text": text,
            "source": str(file_path),
            "page": None,
            "paragraph": None
        })

    return documents


# ============================================================
# UNIVERSAL DOCUMENT LOADER
# ============================================================

def load_document(file_path):

    file_path = Path(file_path)

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    elif extension == ".txt":
        return load_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )


# ============================================================
# FILE DISCOVERY
# ============================================================

def discover_files(input_path):

    input_path = Path(input_path)

    if not input_path.exists():

        raise FileNotFoundError(
            f"Path does not exist: {input_path}"
        )

    if input_path.is_file():

        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:

            raise ValueError(
                "Supported files are PDF, DOCX and TXT."
            )

        return [input_path]

    files = []

    for file_path in input_path.rglob("*"):

        if file_path.is_file():

            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:

                files.append(file_path)

    return sorted(files)


# ============================================================
# DOCUMENT INGESTION
# ============================================================

def ingest_documents(file_paths):

    all_documents = []

    for file_path in file_paths:

        try:

            documents = load_document(file_path)

            all_documents.extend(documents)

            print(
                f"Loaded: {file_path} | "
                f"Extracted sections: {len(documents)}"
            )

        except Exception as error:

            print(
                f"Skipping {file_path} due to error: {error}"
            )

    if not all_documents:

        raise ValueError(
            "No readable text could be extracted."
        )

    return all_documents


# ============================================================
# CHUNKING
# ============================================================

def create_chunks(documents):

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE,

        chunk_overlap=CHUNK_OVERLAP,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]

    )

    chunks = []

    for document in documents:

        split_texts = text_splitter.split_text(
            document["text"]
        )

        for chunk_number, text_chunk in enumerate(
            split_texts, start=1
        ):

            chunks.append({

                "text": text_chunk,

                "source": document["source"],

                "page": document.get("page"),

                "paragraph": document.get("paragraph"),

                "chunk_number": chunk_number

            })

    if not chunks:

        raise ValueError("Chunk creation failed.")

    return chunks


# ============================================================
# METADATA PREPARATION
# ============================================================

def prepare_metadata(chunk):

    metadata = {

        "source": chunk["source"],

        "chunk_number": chunk["chunk_number"]

    }

    if chunk.get("page") is not None:

        metadata["page"] = chunk["page"]

    if chunk.get("paragraph") is not None:

        metadata["paragraph"] = chunk["paragraph"]

    return metadata


# ============================================================
# CHROMADB SETUP
# ============================================================

def setup_vector_database():

    client = chromadb.PersistentClient(
        path=DB_PATH
    )

    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        metadata={
            "hnsw:space": "cosine"
        }

    )

    return collection


# ============================================================
# VECTOR DATABASE BUILDING
# ============================================================

def build_vector_database(
    collection,
    chunks,
    embedding_model
):

    print("\nGenerating document embeddings...")

    chunk_texts = [
        chunk["text"] for chunk in chunks
    ]

    embeddings = embedding_model.encode(

        chunk_texts,

        show_progress_bar=True,

        normalize_embeddings=True

    )

    print("\nUpdating vector database...")

    # Remove old records before rebuilding this collection.

    existing_records = collection.get(
        include=[]
    )

    existing_ids = existing_records["ids"]

    if existing_ids:

        collection.delete(
            ids=existing_ids
        )

    batch_size = 100

    for start in range(0, len(chunks), batch_size):

        end = start + batch_size

        batch_chunks = chunks[start:end]

        batch_embeddings = embeddings[start:end]

        batch_ids = []

        batch_documents = []

        batch_metadatas = []

        for chunk in batch_chunks:

            unique_text = (
                chunk["source"]
                + chunk["text"]
                + str(chunk["chunk_number"])
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            batch_ids.append(chunk_id)

            batch_documents.append(
                chunk["text"]
            )

            batch_metadatas.append(
                prepare_metadata(chunk)
            )

        collection.add(

            ids=batch_ids,

            documents=batch_documents,

            embeddings=batch_embeddings.tolist(),

            metadatas=batch_metadatas

        )

    print(
        f"Vector database ready. Total chunks: {len(chunks)}"
    )

    return embeddings


# ============================================================
# BM25 SEARCH ENGINE
# ============================================================

def tokenize_text(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


def build_bm25(chunks):

    tokenized_chunks = [

        tokenize_text(chunk["text"])

        for chunk in chunks

    ]

    bm25 = BM25Okapi(tokenized_chunks)

    return bm25


# ============================================================
# HYBRID RETRIEVAL
# ============================================================

def retrieve_chunks(
    question,
    chunks,
    collection,
    embedding_model,
    bm25
):

    query_embedding = embedding_model.encode(

        question,

        normalize_embeddings=True

    )

    # --------------------------------------------------------
    # SEMANTIC VECTOR SEARCH
    # --------------------------------------------------------

    vector_results = collection.query(

        query_embeddings=[
            query_embedding.tolist()
        ],

        n_results=min(
            VECTOR_TOP_K,
            len(chunks)
        ),

        include=[
            "distances",
            "metadatas",
            "documents"
        ]

    )

    # --------------------------------------------------------
    # BM25 KEYWORD SEARCH
    # --------------------------------------------------------

    tokenized_query = tokenize_text(
        question
    )

    bm25_scores = bm25.get_scores(
        tokenized_query
    )

    bm25_indices = bm25_scores.argsort()[::-1]

    bm25_indices = bm25_indices[
        :min(BM25_TOP_K, len(chunks))
    ]

    # --------------------------------------------------------
    # HYBRID RANK FUSION
    # --------------------------------------------------------

    combined_scores = {}

    vector_ids = vector_results["ids"][0]

    vector_distances = vector_results["distances"][0]

    vector_documents = vector_results["documents"][0]

    vector_metadata = vector_results["metadatas"][0]

    # Vector ranking score.

    for rank, chunk_id in enumerate(vector_ids):

        rank_score = 1 / (rank + 1)

        combined_scores[chunk_id] = {

            "score": VECTOR_WEIGHT * rank_score,

            "text": vector_documents[rank],

            "metadata": vector_metadata[rank]

        }

    # BM25 ranking score.

    for rank, chunk_index in enumerate(bm25_indices):

        chunk = chunks[chunk_index]

        chunk_id = hashlib.sha256(

            (
                chunk["source"]
                + chunk["text"]
                + str(chunk["chunk_number"])
            ).encode("utf-8")

        ).hexdigest()

        rank_score = 1 / (rank + 1)

        bm25_contribution = (
            BM25_WEIGHT * rank_score
        )

        if chunk_id in combined_scores:

            combined_scores[chunk_id]["score"] += (
                bm25_contribution
            )

        else:

            combined_scores[chunk_id] = {

                "score": bm25_contribution,

                "text": chunk["text"],

                "metadata": prepare_metadata(chunk)

            }

    # --------------------------------------------------------
    # FINAL RANKING
    # --------------------------------------------------------

    ranked_chunks = sorted(

        combined_scores.values(),

        key=lambda item: item["score"],

        reverse=True

    )

    final_chunks = ranked_chunks[:FINAL_TOP_K]

    if DEBUG_MODE:

        print("\n--- RETRIEVAL DEBUG ---")

        print("\nVector Search Results:")

        for rank, (distance, text) in enumerate(

            zip(vector_distances, vector_documents),

            start=1

        ):

            print(
                f"Rank {rank} | Distance: {distance:.4f}"
            )

            print(text[:200])

        print("\nHybrid Results:")

        for result in final_chunks:

            print(
                "Hybrid Score:",
                round(result["score"], 4)
            )

            print(
                "Source:",
                result["metadata"]
            )

            print(
                result["text"][:200]
            )

            print("--------------------")

    return final_chunks


# ============================================================
# CONTEXT PREPARATION
# ============================================================

def prepare_context(retrieved_chunks):

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        metadata = chunk["metadata"]

        source = metadata["source"]
        page = metadata.get("page")
        chunk_number = metadata.get("chunk_number")

        context_parts.append(
            f"""
            [Source {index}]

            File: {source}
            Page: {page}
            Chunk: {chunk_number}

            Text:
            {chunk["text"]}
            """
        )

    return "\n\n".join(context_parts)


# ============================================================
# CONVERSATION HISTORY
# ============================================================

def prepare_history(chat_history):

    recent_history = chat_history[-3:]

    history_text = ""

    for chat in recent_history:

        history_text += (
            f"User: {chat['question']}\n"
        )

        history_text += (
            f"AI: {chat['answer']}\n\n"
        )

    return history_text


# ============================================================
# PROMPT BUILDER
# ============================================================


def build_prompt(question, context, history_text):

    prompt = f"""
You are a reliable Document-Based Question Answering Assistant.

STRICT RULES:

1. Answer the question using ONLY the information provided in the retrieved context.
2. Do not use your own general knowledge.
3. Do not invent facts, definitions, or explanations.
4. If the context does not contain enough information, clearly say:
   "The provided document does not contain enough information to answer this question."
5. Carefully understand the context before answering.
6. Use clear and simple language.
7. When answering, cite the relevant source using labels such as [Source 1], [Source 2].
8. Use only source labels that actually appear in the context.
9. Never create fake citations.
10. Conversation history is only for understanding follow-up questions, not as a factual source.

CONVERSATION HISTORY:
{history_text}

RETRIEVED DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    return prompt



# ============================================================
# SOURCE DISPLAY
# ============================================================

def display_sources(retrieved_chunks):

    sources = []

    for chunk in retrieved_chunks:

        metadata = chunk["metadata"]

        reference = metadata["source"]

        if metadata.get("page") is not None:

            reference += (
                f" | Page {metadata['page']}"
            )

        if metadata.get("paragraph") is not None:

            reference += (
                f" | Paragraph {metadata['paragraph']}"
            )

        if reference not in sources:

            sources.append(reference)

    print("\nSources:")

    for source in sources:

        print("-", source)

def initialize_rag(input_path):

    file_paths = discover_files(input_path)

    documents = ingest_documents(file_paths)

    chunks = create_chunks(documents)

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    collection = setup_vector_database()

    build_vector_database(collection, chunks, embedding_model)

    bm25 = build_bm25(chunks)

    return {
        "chunks": chunks,
        "embedding_model": embedding_model,
        "collection": collection,
        "bm25": bm25
    }

def answer_question(
    question,
    rag_system,
    chat_history
):

    chunks = rag_system["chunks"]

    embedding_model = rag_system["embedding_model"]

    collection = rag_system["collection"]

    bm25 = rag_system["bm25"]

    retrieved_chunks = retrieve_chunks(
        question,
        chunks,
        collection,
        embedding_model,
        bm25
    )

    context = prepare_context(retrieved_chunks)

    history_text = prepare_history(chat_history)

    prompt = build_prompt(
        question,
        context,
        history_text
    )

    response = ollama.generate(
        model=LLM_MODEL,
        prompt=prompt
    )

    answer = response.response

    chat_history.append({
        "question": question,
        "answer": answer
    })

    if len(chat_history) > HISTORY_LIMIT:
        chat_history.pop(0)

    sources = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk["metadata"]

        sources.append({
            "citation": f"Source {index}",
            "source": Path(metadata["source"]).name,
            "page": metadata.get("page"),
            "chunk_number": metadata.get("chunk_number")
        })

    return {
        "answer": answer,
        "sources": sources
    }

# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    print("=" * 50)

    print("ADVANCED DOCUMENT RAG CHATBOT")

    print("=" * 50)

    input_path = input(

        "\nEnter a PDF, DOCX, TXT file path "
        "or a folder path:\n> "

    ).strip().strip('"')

    # --------------------------------------------------------
    # FILE DISCOVERY
    # --------------------------------------------------------

    try:

        file_paths = discover_files(
            input_path
        )

        print(
            f"\nDiscovered {len(file_paths)} supported files."
        )

    except Exception as error:

        print(
            "File discovery error:",
            error
        )

        return

    # --------------------------------------------------------
    # DOCUMENT INGESTION
    # --------------------------------------------------------

    try:

        documents = ingest_documents(
            file_paths
        )

    except Exception as error:

        print(
            "Document ingestion error:",
            error
        )

        return

    # --------------------------------------------------------
    # CHUNKING
    # --------------------------------------------------------

    try:

        chunks = create_chunks(
            documents
        )

        print(
            f"\nTotal document chunks: {len(chunks)}"
        )

    except Exception as error:

        print(
            "Chunking error:",
            error
        )

        return

    # --------------------------------------------------------
    # EMBEDDING MODEL
    # --------------------------------------------------------

    try:

        print(
            "\nLoading embedding model..."
        )

        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

    except Exception as error:

        print(
            "Embedding model error:",
            error
        )

        return

    # --------------------------------------------------------
    # VECTOR DATABASE
    # --------------------------------------------------------

    try:

        collection = setup_vector_database()

        embeddings = build_vector_database(

            collection,

            chunks,

            embedding_model

        )

    except Exception as error:

        print(
            "Vector database error:",
            error
        )

        return

    # --------------------------------------------------------
    # BM25
    # --------------------------------------------------------

    try:

        bm25 = build_bm25(
            chunks
        )

    except Exception as error:

        print(
            "BM25 initialization error:",
            error
        )

        return

    # --------------------------------------------------------
    # CHAT HISTORY
    # --------------------------------------------------------

    chat_history = []

    print("\nChatbot ready!")

    print("Commands: exit | reset")

    print("=" * 50)

    # --------------------------------------------------------
    # CHAT LOOP
    # --------------------------------------------------------

    while True:

        user_question = input(
            "\nYou: "
        ).strip()

        if user_question.lower() == "exit":

            print(
                "\nAI: Goodbye!"
            )

            break

        if user_question.lower() == "reset":

            chat_history = []

            print(
                "AI: Conversation history cleared."
            )

            continue

        if not user_question:

            print(
                "AI: Please enter a question."
            )

            continue

        # ----------------------------------------------------
        # FOLLOW-UP QUERY PREPARATION
        # ----------------------------------------------------

        if chat_history:

            previous_question = (
                chat_history[-1]["question"]
            )

            search_query = (
                previous_question
                + " "
                + user_question
            )

        else:

            search_query = user_question

        # ----------------------------------------------------
        # HYBRID RETRIEVAL
        # ----------------------------------------------------

        try:

            retrieved_chunks = retrieve_chunks(

                search_query,

                chunks,

                collection,

                embedding_model,

                bm25

            )

        except Exception as error:

            print(
                "Retrieval error:",
                error
            )

            continue

        if not retrieved_chunks:

            print(
                "AI: No relevant information was retrieved."
            )

            continue

        # ----------------------------------------------------
        # CONTEXT
        # ----------------------------------------------------

        context = prepare_context(
            retrieved_chunks
        )

        history_text = prepare_history(
            chat_history
        )

        # ----------------------------------------------------
        # PROMPT
        # ----------------------------------------------------

        prompt = build_prompt(

            user_question,

            context,

            history_text

        )

        # ----------------------------------------------------
        # LLM GENERATION
        # ----------------------------------------------------

        try:

            response = ollama.generate(

                model=LLM_MODEL,

                prompt=prompt

            )

            answer = response.response

            print(
                "\nAI:",
                answer
            )

        except Exception as error:

            print(
                "\nAI generation error:",
                error
            )

            print(
                "Check whether Ollama is running "
                "and the model is available."
            )

            continue

        # ----------------------------------------------------
        # SAVE CHAT HISTORY
        # ----------------------------------------------------

        chat_history.append({

            "question": user_question,

            "answer": answer

        })

        if len(chat_history) > HISTORY_LIMIT:

            chat_history.pop(0)

        # ----------------------------------------------------
        # SOURCE REFERENCES
        # ----------------------------------------------------

        display_sources(
            retrieved_chunks
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
