# -*- coding: utf-8 -*-

import argparse
import logging
import os
import sys
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_openai import ChatOpenAI

from langchain_classic.chains import RetrievalQA
from langchain_classic.retrievers import MultiQueryRetriever

from pydantic import SecretStr
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ark_embedding import ArkEmbeddings

CHAT_API_KEY = os.environ["CHAT_API_KEY"]
CHAT_BASE_URL = os.environ["CHAT_BASE_URL"]
CHAT_MODEL = os.environ["CHAT_MODEL"]

EMBEDDING_API_KEY = os.environ["EMBEDDING_API_KEY"]
EMBEDDING_BASE_URL = os.environ["EMBEDDING_BASE_URL"]
EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]

CHUNK_SIZE = 200
CHUNK_OVERLAP = 10

DOC_BASE_DIR = './docs'

COLLECTION_NAME = "papers"

doc_base_dir = DOC_BASE_DIR
docs = []
for file in os.listdir(doc_base_dir):
    file_path = os.path.join(doc_base_dir, file)
    try:
        if file.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
                docs.extend(loader.load())
        elif file.endswith('.docx'):
                loader = Docx2txtLoader(file_path)
                docs.extend(loader.load())
        elif file.endswith('.txt'):
                loader = TextLoader(file_path)
                docs.extend(loader.load())
        else:
              print(f"Error load {file_path}: unsupported file suffix")
    except Exception as e:
        print(f"Error loading {file_path}: {e}")

text_splitter = RecursiveCharacterTextSplitter(chunk_size = CHUNK_SIZE, chunk_overlap = CHUNK_OVERLAP)
chunked_docs = text_splitter.split_documents(docs)

print(f"Embedding starting, total documents: {len(chunked_docs)} ...")

embeddings = ArkEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=SecretStr(EMBEDDING_API_KEY),
    base_url=EMBEDDING_BASE_URL
)

qdrant_cli = QdrantClient(location=":memory:")

try:
    qdrant_cli.delete_collection(collection_name=COLLECTION_NAME)
except:
    pass  # Collection doesn't exist, which is fine

try:
    # Get embedding size by embedding a sample text
    sample_embedding = embeddings.embed_query("test")
    embedding_size = len(sample_embedding)
    print(f"Detected embedding size: {embedding_size}")
except Exception as e:
    raise ValueError(f"Error detecting embedding size: {e}")

qdrant_cli.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=embedding_size,
        distance=Distance.COSINE
    )
)

vec_store = QdrantVectorStore(
    client=qdrant_cli,
    collection_name=COLLECTION_NAME,
    embedding=embeddings,
    distance=Distance.COSINE,
)

vec_store.add_documents(chunked_docs)

logging.basicConfig()
logging.getLogger('langchain.retrievers.multi_query').setLevel(logging.INFO)

llm = ChatOpenAI(
      model=CHAT_MODEL,
      temperature=0.5,
      api_key=SecretStr(CHAT_API_KEY),
      base_url=CHAT_BASE_URL,
)

qa_chain = RetrievalQA.from_chain_type(
      retriever=MultiQueryRetriever.from_llm(
            retriever=vec_store.as_retriever(),
            llm=llm,
      ),
      llm=llm,
)

# question = "原神派蒙的真实身份是谁？"
parser = argparse.ArgumentParser(description='Document QA System')
parser.add_argument('--quest', type=str, help='Question to ask about the documents')
args = parser.parse_args()
if args.quest:
    print(f"Question: {args.quest}")
    result = qa_chain.invoke({"query": args.quest})
    print(f"Answer: {result['result']}")
    sys.exit(0)
else:
    parser.print_help()
    sys.exit(1)
