from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

print("Step 1: Loading the PDF document...")
loader = PyPDFLoader("docs/mydoc.pdf")  # 👈 Replace with your file path
documents = loader.load()
print(f"Step 1 completed: Loaded {len(documents)} pages.\n")

print("Step 2: Splitting document into chunks...")
text_splitter = CharacterTextSplitter(chunk_size=250, chunk_overlap=10)
docs = text_splitter.split_documents(documents)
print(f"Step 2 completed: Created {len(docs)} text chunks.\n")

print("Step 3: Initializing Hugging Face embeddings (MiniLM)...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("Step 3 completed: Embedding model initialized.\n")

print("Step 4: Creating/loading Chroma vector store and adding documents...")
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)
print("Step 4 completed: Vector store ready.\n")

print("Step 5: Loading Ollama LLM (smollm:135m)...")
llm = Ollama(model="smollm:135m")
print("LLM", llm)
print("Step 5 completed: Ollama LLM loaded.\n")

print("Step 6: Creating RetrievalQA chain...")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)
print("Step 6 completed: RetrievalQA chain created.\n")

print("Step 7: Sending query to the model...")
query = "Summarize the document."
result = qa_chain.invoke(query)
print("Step 7 completed: Received answer.\n")

print("\n🧠 Answer:\n", result['result'])
print("\n📄 Source Document(s):")
for doc in result['source_documents']:
    print("-", doc.metadata['source'])
    print(doc.page_content[:300], "...\n")
