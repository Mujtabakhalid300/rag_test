import time
import os
import json
import pandas as pd
from docx2python import docx2python
from PyPDF2 import PdfReader
import numpy as np
import re



from llama_index.core import VectorStoreIndex, Document
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.core import load_index_from_storage
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Settings
from llama_index.core.indices.postprocessor import SentenceTransformerRerank
import faiss
import config

# -------- Loaders for each file type (Your existing code) --------

index = None # Initialize index variable



def has_folder_changed(directory, previous_snapshot=None):
    """
    Check if any files have been added, deleted, or modified (based on mtime and size).

    Args:
        directory (str): Path to directory to check.
        previous_snapshot (dict or None): Dict of {filepath: (mtime, size)} from previous run.

    Returns:
        tuple: (changed: bool, current_snapshot: dict)
    """
    current_snapshot = {}
    for root, _, files in os.walk(directory):
        for fname in files:
            full_path = os.path.join(root, fname)
            try:
                stat = os.stat(full_path)
                current_snapshot[full_path] = (stat.st_mtime, stat.st_size)
            except FileNotFoundError:
                # File disappeared during scan — treat as change
                return True, current_snapshot

    if previous_snapshot is None:
        # First run, consider changed to create embeddings
        return True, current_snapshot

    prev_files = set(previous_snapshot.keys())
    curr_files = set(current_snapshot.keys())

    # Check if files were added or deleted
    if prev_files != curr_files:
        return True, current_snapshot

    # Check if any file modified based on mtime or size
    for f in curr_files:
        if previous_snapshot.get(f) != current_snapshot.get(f):
            return True, current_snapshot

    # No changes detected
    return False, current_snapshot



def load_txt_md(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_docx(filename):
    # Open and parse the DOCX file
    with docx2python(filename) as doc:
        # Print plain text of the whole document
        data = doc.text  # includes headers, body, footnotes, endnotes, comments
        data = re.sub(r'\n{2,}', '\n', data)
    
        return doc.text

def load_pdf(file_path):
    pdf = PdfReader(file_path)
    data = "\n".join([page.extract_text() or "" for page in pdf.pages])

    return data

def load_csv(file_path):
    df = pd.read_csv(file_path)
    return df.to_string(index=False)

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = json.load(f)
    if isinstance(content, list):
        return "\n".join([json.dumps(item, indent=2) for item in content])
    return json.dumps(content, indent=2)

# -------- Universal Loader (Your existing code) --------

def load_documents_from_folder(folder_path):
    all_docs = []
    loaders = {
        ".txt": load_txt_md,
        ".md": load_txt_md,
        ".docx": load_docx,
        ".pdf": load_pdf,
        ".csv": load_csv,
        ".json": load_json
    }

    # Use os.walk to traverse all subdirectories
    for root, _, files in os.walk(folder_path):
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            full_path = os.path.join(root, filename) # Use root to get the correct full path

            if ext in loaders:
                try:
                    content = loaders[ext](full_path)
                    # Store the relative path or full path in metadata if useful for tracing
                    relative_path = os.path.relpath(full_path, folder_path)
                    all_docs.append(Document(text=content, metadata={"filename": filename, "full_path": full_path, "relative_path": relative_path}))
                    print(f"✅ Loaded: {relative_path}")
                except Exception as e:
                    with open("Errors.txt", "a", encoding="utf-8") as w:
                        w.write(f"⚠️ Failed to load {relative_path}: {e}---{time.strftime("%Y-%m-%d %H:%M:%S")}")
            else:
                print(f"⏩ Skipped: {filename} (unsupported file type)")

    return all_docs

def rewrite_query(llm, query):
    prompt = config.REWRITING_PROMPT.format(query=query)
    response = llm.complete(prompt)
    return response.text.strip()

# -------- Main RAG Pipeline --------
llm = Ollama(model=config.LLM_MODEL, request_timeout=config.LLM_REQUEST_TIMEOUT) # Change to 'mistral', 'phi3', etc. if needed

embed_model = HuggingFaceEmbedding(
    model_name=config.EMBEDDING_MODEL,
    normalize=config.NORMALIZE_EMBEDDING # Crucial for cosine similarity with FAISS IndexFlatIP
)
parser = SentenceSplitter(chunk_size=config.PARSER_CHUNK_SIZE, chunk_overlap=config.PARSER_CHUNK_OVERLAP)
Settings.llm = llm
Settings.embed_model = embed_model
Settings.node_parser = parser


PERSIST_DIR = "storage"
index_exists_on_disk = os.path.exists(os.path.join(PERSIST_DIR, "default__vector_store.json"))

# if index_exists_on_disk:
#     print(f"\n--- Loading existing index from {PERSIST_DIR} ---")
#     try:
#         # Rebuild storage context from the persisted directory
#         faiss_index_load = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
#         vector_store_load = FaissVectorStore(faiss_index=faiss_index_load)
#         storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR, vector_store=vector_store_load)

#         # Load the index from storage
#         index = load_index_from_storage(storage_context=storage_context)
#         print(f"Existing index loaded successfully.{index}")
    
#     except Exception as e:
#         print(f"⚠️ Error loading index from {PERSIST_DIR}: {e}")
#         print("Attempting to rebuild index from scratch due to load error.")
#         # Fallback to rebuilding if loading fails (e.g., corrupted files)
#         index_exists_on_disk = False # Force rebuild path
#         # You might want to clean up corrupted files here:
#         # import shutil
#         # shutil.rmtree(PERSIST_DIR)
# else:
#     print(f"\n--- REBUILDING ---")

documents = load_documents_from_folder(config.DOCUMENTS_DIRECTORY)
faiss_index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
vector_store = FaissVectorStore(faiss_index=faiss_index)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
index.storage_context.persist(persist_dir=PERSIST_DIR)




    # pass
# Load documents

# Embeddings
# CHANGE HERE: Use BAAI/bge-M3 and update dimension
print(f"Using Embedding Model: {embed_model.model_name}")
print(f"Embedding Dimension: {config.EMBEDDING_DIMENSION}")

# --- Test Embedding Norm ---
print("\n--- Testing HuggingFaceEmbedding Norm (BAAI/bge-M3) ---")
try:
    test_text = "The quick brown fox jumps over the lazy dog."
    test_embedding_list = embed_model.get_text_embedding(test_text)
    test_embedding_np = np.array(test_embedding_list)

    print(f"Embedding type: {type(test_embedding_list)}")
    print(f"Embedding shape (as numpy array): {test_embedding_np.shape}")
    print(f"Embedding first 5 values: {test_embedding_np[:5]}")

    embedding_norm = np.linalg.norm(test_embedding_np)
    print(f"Embedding L2 Norm (should be close to 1.0 if unit vector): {embedding_norm:.4f}")
except Exception as e:
    print(f"Error during test embedding norm calculation: {e}")
print("------------------------------------")


# Local LLM (Ollama)

# Chunking
# BGE-M3 supports up to 8192 tokens. You might consider larger chunk_size if your
# documents benefit from more context, but 512 is a good general starting point.


# --- NEW: Get nodes directly from the parser before indexing ---
print("\nSplitting documents into nodes (chunks) and inspecting metadata...")
# nodes = parser.get_nodes_from_documents(documents)

# # You can now iterate through these 'nodes' to inspect them
# for i, node in enumerate(nodes[:10]): # Print details for the first 10 nodes as an example
#     print(f"\n--- Node {i+1} ---")
#     print(f"Node ID: {node.id_}")
#     print(f"Node Text (first 200 chars): {node.text[:200].replace('\n', ' ')}...")
#     print(f"Node Metadata: {node.metadata}")
#     print("-" * 30)
# print("\nFinished inspecting first 10 nodes. Proceeding with indexing...")
# --- END NEW ---


# Set global LlamaIndex settings

# # Vector DB (FAISS)
# # CHANGE HERE: Use IndexFlatIP for cosine similarity with normalized embeddings
# faiss_index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
# vector_store = FaissVectorStore(faiss_index=faiss_index)
# storage_context = StorageContext.from_defaults(vector_store=vector_store)

# # Build index
# print("\nBuilding index...")
# index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
# print("Index built successfully.")

# Initialize the Re-ranker
reranker = SentenceTransformerRerank(
    model=config.SENTENCE_TRANSFORMER_RERANK_MODEL, # This is a good general-purpose re-ranker
    top_n= config.RERANKER_TOP_N # Keep the top 3 most relevant nodes after re-ranking
)

my_system_prompt = config.SYSTEM_PROMPT


# Create a QueryEngine that uses the configured retriever
query_engine = index.as_query_engine( similarity_top_k=config.QUERY_SIMILARITY_TOP_K, # Retrieve a broader set of documents for the reranker to work on
    node_postprocessors=[reranker], system_prompt = my_system_prompt)

print("\n🧠 RAG Ready. Type 'exit' to quit.\n")
while True:
    original_query = input("Ask: ")
    if original_query.lower() in {"exit", "quit"}:
        break

    # ✨ Rewriting the query
    print("\n✍️ Rewriting query to improve retrieval...")
    # query = rewrite_query(llm, original_query)
    # print(f"🔁 Rewritten Query: {query}")

    # 💬 Generate and display the model response
    print("\n💬 Generating response...")
    response = query_engine.query(original_query)
    print(f"\nModel Response:\n{response}\n")

    print("\n🔍 Retrieving documents based on query similarity (with re-ranking)...")
    retrieved_nodes = response.source_nodes

    print("\n📊 Retrieved Documents and Similarity Scores (after re-ranking):")
    if not retrieved_nodes:
        print(" - No documents retrieved for this query.")
    else:
        sorted_nodes = sorted(retrieved_nodes, key=lambda x: x.score if x.score is not None else -1, reverse=True)
        for i, node in enumerate(sorted_nodes):
            filename = node.metadata.get("filename", "N/A")
            score = node.score
            content_preview = node.text[:200].replace('\n', ' ') + '...'

            print(f"--- Document {i+1} ---")
            print(f"Filename: {filename}")
            print(f"Re-ranker Score: {score:.4f}")
            print(f"Content Preview: {content_preview}")
            print("-" * 30)
    print("\n")
