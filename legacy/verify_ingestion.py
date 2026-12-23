import os
from dotenv import load_dotenv, find_dotenv
from langchain_ibm import WatsonxEmbeddings
from langchain_astradb import AstraDBVectorStore

# Load environment variables
load_dotenv(find_dotenv(), override=True)

# Configuration
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")
ASTRA_DB_KEYSPACE = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")
ASTRA_TABLE_NAME = os.getenv("ASTRA_TABLE_NAME", "crop_evaluation_table")

WATSONX_APIKEY = os.getenv("WATSONX_APIKEY")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")
WATSONX_URL = os.getenv("WATSONX_URL", "https://eu-gb.ml.cloud.ibm.com")

def verify_data():
    print("Initializing Watsonx Embeddings...")
    embeddings = WatsonxEmbeddings(
        model_id="ibm/slate-30m-english-rtrvr-v2",
        url=WATSONX_URL,
        apikey=WATSONX_APIKEY,
        project_id=WATSONX_PROJECT_ID,
    )

    print(f"Connecting to Astra DB table: {ASTRA_TABLE_NAME}...")
    vector_store = AstraDBVectorStore(
        embedding=embeddings,
        collection_name=ASTRA_TABLE_NAME,
        api_endpoint=ASTRA_DB_API_ENDPOINT,
        token=ASTRA_DB_APPLICATION_TOKEN,
        namespace=ASTRA_DB_KEYSPACE,
    )

    query = "fertilizer management"
    print(f"Querying for: '{query}'")
    
    try:
        results = vector_store.similarity_search(query, k=3)
        if results:
            print(f"\nSuccess! Found {len(results)} results.")
            for i, doc in enumerate(results):
                print(f"\nResult {i+1}:")
                print(f"Content: {doc.page_content[:200]}...")
                print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        else:
            print("\nNo results found. Ingestion might have failed or data is missing.")
            
    except Exception as e:
        print(f"Error during query: {e}")

if __name__ == "__main__":
    verify_data()
