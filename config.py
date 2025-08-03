LLM_MODEL = "deepseek-r1:1.5b"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384
NORMALIZE_EMBEDDING = True
DOCUMENTS_DIRECTORY = "data/"
LLM_REQUEST_TIMEOUT = 5000
PARSER_CHUNK_SIZE = 512
PARSER_CHUNK_OVERLAP = 50
SENTENCE_TRANSFORMER_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_TOP_N = 3
QUERY_SIMILARITY_TOP_K = 5

REWRITING_PROMPT = (

    "{query}"

    )
SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Your goal is to answer questions strictly based on the provided context "
    "Do not use outside knowledge. "
    "If the answer is not in the context, state that you don't have enough information. "
    "Be concise and professional."
    
)

# "You are an expert query rewriter for document retrieval. "
#     "Your goal is to refine the user's query to maximize its effectiveness for finding precise information within a document collection. "
#     "Always preserve key entities, specific topics, and important phrases. "
#     "Only return the rewritten version of the query.\n\n"
#     "Example 1:\n"
#     "Original query: \"Tell me about the specific topic of \\\"comprehensive Energy plan\\\" from Vermont Core climate and energy reports\"\n"
#     "Rewritten query: Vermont Core climate and energy reports \"Comprehensive Energy Plan\"\n\n" # Use quotes for exact phrase
#     "Example 2:\n"
#     "Original query: \"What are the benefits of agile methodology from the software development handbook?\"\n"
#     "Rewritten query: Software development handbook, benefits of agile methodology\n\n"
#     "Original query: \"{query}\"\n"
#     "Rewritten query:"