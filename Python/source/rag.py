"""
RAG with langchain and vector db storrage with pgvector
"""

import httpx
from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import literal
from pgvector.sqlalchemy import Vector
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from models import Embedding, Resource


embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")

# using embedding model through LM studio
# EMBEDDING_MODEL = "text-embedding-bge-large-en-v1.5"
# EMBEDDING_BASE_URL = "http://localhost:1234/v1"
# API_KEY = "dummy-key"

class ResourceCreate(BaseModel):
    """
    Schema for adding a resource to the vector db
    """
    content: str


async def create_resource( db: AsyncSession, input: ResourceCreate):
    """
    Add a resource and it's embedding to the vector db
    """

    resource = Resource(content=input.content)
    db.add(resource)
    await db.flush()

    embedding = await generate_embedding(input.content)

    db.add(
        Embedding(
            resource_id=resource.id,
            content=input.content,
            embedding=embedding,
        )
    )

    await db.commit()
    return "Resource successfully created and embedded."


async def generate_embedding(text: str) -> list[float]:
    """
    Take in a text string and generate an embedding from it
    """

    text = text.replace("\n", " ")
    result = embeddings.embed_query(text)
    return result
    # model stored in .cache/hugginface/hub

    # using embedding model through LM studio
    # async with httpx.AsyncClient() as client:
    #     res = await client.post(
    #         f"{EMBEDDING_BASE_URL}/embeddings",
    #         headers={
    #             "Authorization": f"Bearer {API_KEY}",
    #         },
    #         json={
    #             "model": EMBEDDING_MODEL,
    #             "input": text,
    #         },
    #     )
    #     res.raise_for_status()
    #     return res.json()["data"][0]["embedding"]


async def find_relevant_content( db: AsyncSession, user_query_embedding: list[float] ):
    """
    Take a query embedding and compare it to the embeddings in the vector db
    return up to 4 of the vectors with atleast 0.5 similarity
    """

    query_vector = literal(
        user_query_embedding,
        type_=Vector(1024),
    )

    similarity = 1 - func.cosine_distance(
        Embedding.embedding,
        query_vector,
    )

    stmt = (
        select(
            Embedding.content.label("name"),
            similarity.label("similarity"),
        )
        .where(similarity > 0.5)
        .order_by(desc(similarity))
        .limit(4)
    )

    result = await db.execute(stmt)
    return result.all()


def chunking(path: str):
    """
    Load the PDFs and convert them to chunks
    """

    loader = DirectoryLoader(
        path,
        glob="**/*.pdf",
        loader_cls=UnstructuredPDFLoader,
        loader_kwargs={
            "mode": "elements",
            "strategy": "auto"
        }
    )

    documents = loader.load()

    # set up the file the text splitter to create chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512, chunk_overlap=20, separators=["\n\n", "\n", "."],
    )

    # create the chunks
    chunks = text_splitter.split_documents(documents)
    chunks = [clean_metadata(d) for d in chunks]

    print("Done preprocessing. Created", len(chunks), "chunks")
    return chunks


def clean_metadata(doc):
    """
    Clean the metadata that UnstructuredPDFLoader outputs
    """

    allowed_keys = ["source", "page_number", "category"]
    clean = {}

    for k in allowed_keys:
        if k in doc.metadata:
            clean[k] = str(doc.metadata[k])

    doc.metadata = clean
    return doc
