#reuired libraries
#pip install langchain pypdf pinecone-client sentence-transformers langchain-pinecone




import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# 1. Load PDFs (import lazily so the API service can run without langchain-community)
def load_documents(folder):
    from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
    loader = DirectoryLoader(folder, glob="*.pdf", loader_cls=PyPDFLoader)
    return loader.load()

# 2. Split text into chunks
def split_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)

# 3. Load embedding model
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4. Upload to Pinecone
def upload_to_pinecone(text_chunks, index_name="mhmb"):
    from langchain_pinecone import PineconeVectorStore
    from pinecone import Pinecone, ServerlessSpec
    pc = Pinecone(api_key=PINECONE_API_KEY)

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    embeddings = get_embeddings()
    PineconeVectorStore.from_documents(
        documents=text_chunks,
        embedding=embeddings,
        index_name=index_name
    )

if __name__ == "__main__":
    print("📚 Loading medical PDFs...")
    docs = load_documents("Data/")
    print(f"📄 Loaded {len(docs)} documents.")

    print("✂️ Splitting into chunks...")
    chunks = split_chunks(docs)
    print(f"✅ Created {len(chunks)} text chunks.")

    print("📡 Uploading to Pinecone...")
    upload_to_pinecone(chunks)
    print("🎉 Done: Your medical books are now searchable.")
