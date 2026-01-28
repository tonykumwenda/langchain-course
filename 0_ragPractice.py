#Implemented langchain text splitter, loader and open ai embeddings then stored them in the pinecone vector store
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings ##encoder/embedder
from langchain_pinecone import PineconeVectorStore

load_dotenv()

# loader = TextLoader("./mediumblog.txt")


if __name__== "__main__":
    print("Ingesting...")
    loader = TextLoader(r"C:\Users\tonyk\Downloads\langchain-course\mediumblog.txt", encoding= 'UTF-8')
    document = loader.load()
    
    print("splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    #not too small to the point that you lose semantic but not too large to reduce llm effectiveness and comprehension
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")

    embeddings = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))
    print("ingesting...")
    PineconeVectorStore.from_documents(texts, embeddings, index_name=os.environ['INDEX_NAME'])
    print("FINISHED")