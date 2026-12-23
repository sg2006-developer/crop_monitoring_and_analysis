import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ibm import WatsonxEmbeddings
from langchain_astradb import AstraDBVectorStore

# Load environment variables
load_dotenv(override=True)

# Configuration
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")
ASTRA_DB_KEYSPACE = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")
ASTRA_TABLE_NAME = os.getenv("ASTRA_TABLE_NAME", "crop_evaluation_table")

WATSONX_APIKEY = os.getenv("WATSONX_APIKEY")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")
WATSONX_URL = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

def ingest_documents():
    # 1. Initialize Embedding Model
    print("Initializing Watsonx Embeddings...")
    print(f"URL: {WATSONX_URL}")
    print(f"Project ID: {WATSONX_PROJECT_ID}")
    embeddings = WatsonxEmbeddings(
        model_id="ibm/slate-30m-english-rtrvr-v2",
        url=WATSONX_URL,
        apikey=WATSONX_APIKEY,
        project_id=WATSONX_PROJECT_ID,
    )

    # 2. Check for PDF files
    pdf_files = glob.glob("*.pdf")
    if not pdf_files:
        print("No PDF files found in the current directory.")
        return

    print(f"Found {len(pdf_files)} PDFs: {pdf_files}")

    all_splits = []

    # 3. Load and Split PDFs
    for pdf_file in pdf_files:
        print(f"Loading {pdf_file}...")
        loader = PyPDFLoader(pdf_file)
        pages = loader.load()
        
        print(f"Splitting {pdf_file}...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        splits = text_splitter.split_documents(pages)
        all_splits.extend(splits)
        print(f"Generated {len(splits)} chunks from {pdf_file}")

    if not all_splits:
        print("No documents to ingest.")
        return

    # 4. Connect to Astra DB and Ingest
    print(f"Connecting to Astra DB table: {ASTRA_TABLE_NAME}...")
    vector_store = AstraDBVectorStore(
        embedding=embeddings,
        collection_name=ASTRA_TABLE_NAME,
        api_endpoint=ASTRA_DB_API_ENDPOINT,
        token=ASTRA_DB_APPLICATION_TOKEN,
        namespace=ASTRA_DB_KEYSPACE,
    )

    # Optional: Clear existing documents to avoid duplicates or errors
    try:
        print("Clearing existing documents in the table...")
        vector_store.delete_collection()
        # Re-initialize after deletion as delete_collection might drop the table
        vector_store = AstraDBVectorStore(
            embedding=embeddings,
            collection_name=ASTRA_TABLE_NAME,
            api_endpoint=ASTRA_DB_API_ENDPOINT,
            token=ASTRA_DB_APPLICATION_TOKEN,
            namespace=ASTRA_DB_KEYSPACE,
        )
    except Exception as e:
        print(f"Warning during clear: {e}")

    print(f"Ingesting {len(all_splits)} chunks into Astra DB...")
    # Using add_documents which handles batching automatically in recent versions, 
    # or we can rely on from_documents if creating fresh used elsewhere, but init is explicit here.
    inserted_ids = vector_store.add_documents(all_splits)
    
    print(f"Successfully ingested {len(inserted_ids)} documents.")

if __name__ == "__main__":
    if not ASTRA_DB_APPLICATION_TOKEN or not WATSONX_APIKEY:
        print("Error: Missing environment variables. Please check .env file.")
    else:
        ingest_documents()
