import time
import os
import json
import pandas as pd
from docx2python import docx2python
from PyPDF2 import PdfReader
import numpy as np
import re
import faiss
import config

from llama_index.core import VectorStoreIndex, Document
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Settings
from llama_index.core.indices.postprocessor import SentenceTransformerRerank
from llama_index.retrievers.bm25 import BM25Retriever

# ---------------- Document Loaders ----------------
def load_txt_md(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def load_docx(filename):
    with docx2python(filename) as doc:
        return re.sub(r'\n{2,}', '\n', doc.text)

def load_pdf(file_path):
    pdf = PdfReader(file_path)
    return "\n".join([page.extract_text() or "" for page in pdf.pages])

def load_csv(file_path):
    df = pd.read_csv(file_path)
    return df.to_string(index=False)

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = json.load(f)
    if isinstance(content, list):
        return "\n".join([json.dumps(item, indent=2) for item in content])
    return json.dumps(content, indent=2)

def load_documents_from_folder(folder_path):
    loaders = {
        ".txt": load_txt_md,
        ".md": load_txt_md,
        ".docx": load_docx,
        ".pdf": load_pdf,
        ".csv": load_csv,
        ".json": load_json
    }
    all_docs = []
    for root, _, files in os.walk(folder_path):
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            full_path = os.path.join(root, filename)
            if ext in loaders:
                try:
                    content = loaders[ext](full_path)
                    relative_path = os.path.relpath(full_path, folder_path)
                    all_docs.append(Document(
                        text=content,
                        metadata={"filename": filename, "full_path": full_path, "relative_path": relative_path}
                    ))
                    print(f"✅ Loaded: {relative_path}")
                except Exception as e:
                    with open("Errors.txt", "a", encoding="utf-8") as w:
                        w.write(f"⚠️ Failed to load {relative_path}: {e}---{time.strftime('%Y-%m-%d %H:%M:%S')}")
            else:
                print(f"⏩ Skipped: {filename} (unsupported file type)")
    return all_docs

# ---------------- Manual Hybrid Retrieval ----------------
def hybrid_retrieve(query, semantic_retriever, bm25_retriever, semantic_weight=0.3, keyword_weight=0.7):
    semantic_results = semantic_retriever.retrieve(query)
    keyword_results = bm25_retriever.retrieve(query)

    scores = {}
    for node in semantic_results:
        scores[node.node_id] = scores.get(node.node_id, 0) + node.score * semantic_weight
    for node in keyword_results:
        scores[node.node_id] = scores.get(node.node_id, 0) + node.score * keyword_weight

    merged_results = {node.node_id: node for node in semantic_results + keyword_results}
    for node_id, node in merged_results.items():
        node.score = scores[node_id]

    return sorted(merged_results.values(), key=lambda x: x.score, reverse=True)

# ---------------- Main ----------------
documents = load_documents_from_folder(config.DOCUMENTS_DIRECTORY)

# LLM
llm = Ollama(model=config.LLM_MODEL, request_timeout=config.LLM_REQUEST_TIMEOUT )

# Embedding Model
embed_model = HuggingFaceEmbedding(
    model_name=config.EMBEDDING_MODEL,
    normalize=config.NORMALIZE_EMBEDDING
)
parser = SentenceSplitter(chunk_size=config.PARSER_CHUNK_SIZE, chunk_overlap=config.PARSER_CHUNK_OVERLAP)
Settings.llm = llm
Settings.embed_model = embed_model
Settings.node_parser = parser

# FAISS (Semantic Search)
faiss_index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
vector_store = FaissVectorStore(faiss_index=faiss_index)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
semantic_index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
semantic_index.storage_context.persist(persist_dir="storage")
semantic_retriever = semantic_index.as_retriever(similarity_top_k=config.QUERY_SIMILARITY_TOP_K)

# BM25 (Keyword Search) ✅ new way for 0.12.x
bm25_retriever = BM25Retriever(
    nodes=documents,
    similarity_top_k=config.QUERY_SIMILARITY_TOP_K
)

# Reranker
reranker = SentenceTransformerRerank(
    model=config.SENTENCE_TRANSFORMER_RERANK_MODEL,
    top_n=config.RERANKER_TOP_N
)

# ---------------- Run Chat Loop ----------------
print("\n🧠 Hybrid RAG Ready. Type 'exit' to quit.\n")
while True:
    query = input("Ask: ")
    if query.lower() in {"exit", "quit"}:
        break

    # Retrieve with both methods & merge
    merged_results = hybrid_retrieve(query, semantic_retriever, bm25_retriever)

    # Apply reranker
    reranked_results = reranker.postprocess_nodes(merged_results, query_str=query)

    # Build context and ask LLM
    context_text = "\n\n".join([node.text for node in reranked_results])
    full_prompt = f"{config.SYSTEM_PROMPT}\n\nContext:\n{context_text}\n\nQuestion:\n{query}\nAnswer:"
    response = llm.complete(full_prompt)

    print(f"\n💬 Model Response:\n{response.text}\n")

    print("\n📊 Retrieved Documents (Hybrid Search Results):")
    for i, node in enumerate(reranked_results):
        print(f"--- Document {i+1} ---")
        print(f"Filename: {node.metadata.get('filename', 'N/A')}")
        print(f"Score: {node.score:.4f}")
        print(f"Preview: {node.text[:200].replace('\n', ' ')}...\n")
