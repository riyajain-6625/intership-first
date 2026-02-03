from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

PDF_PATH = "class python.txt"

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

print(f"PDF loaded successfully: {len(documents)} pages")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)
print(f"Total text chunks created: {len(chunks)}")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded")

vector_db = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

vector_db.save_local("vector_store")

print("Vector database created and saved successfully")
