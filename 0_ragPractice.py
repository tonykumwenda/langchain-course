import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings ##encoder/embedder
from langchain_pinecone import PineconeSparseVectorStore

load_dotenv()

loader = TextLoader("./mediumblog.txt")

def main():
    print("Ingesting...")

if __name__== "__main__":
    main()