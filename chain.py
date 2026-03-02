from pathlib import Path
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

csv_path = Path(__file__).parent / "penguins_size" / "penguins_size.csv"
loader = CSVLoader(file_path=csv_path)
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 20,
)
split_docs = text_splitter.split_documents(documents=docs)
embedder = HuggingFaceEmbeddings(
    model_name = "all-MiniLM-L6-v2"
)

#vector_store = QdrantVectorStore.from_documents(
 #   documents = split_docs,
  #  embedding = embedder,
   # url = "http://localhost:6333",
    #collection_name = "penguins_size",
#)


print("Injection Done")

retriver = QdrantVectorStore.from_existing_collection(
    url = "http://localhost:6333",
    collection_name = "penguins_size",
    embedding = embedder,
)
search_result = retriver.similarity_search(
    query = "What is the average body mass of Adelie penguins?",
    k = 3,
)
print("Relevent chunks", search_result)
