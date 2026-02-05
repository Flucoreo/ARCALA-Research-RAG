"""
Main.py
"""

import asyncio
from db import AsyncSessionLocal, close_db
from rag import (
    generate_embedding,
    find_relevant_content,
    create_resource,
    chunking,
    ResourceCreate
)


async def add_embedding_to_db(text: str):
    """
    Single use adding 1 resource and embedding to the vector db 
    """

    user_input = { "content": text, }

    async with AsyncSessionLocal() as db:
        try:
            resource = ResourceCreate(**user_input)
            res = await create_resource(db, resource)
            return res

        except Exception as e:
            print("createResource failed:", e)
            return e


async def get_similar_vectors_as_text(text: str):
    """
    Get back the similar vectors given an input text query
    """

    async with AsyncSessionLocal() as db:
        try:
            query_embedding = await generate_embedding(text)
            res = await find_relevant_content(db, query_embedding)

            for row in res:
                print({
                    "content": row.name,
                    "similarity": row.similarity,
                })

            return res

        except Exception as e:
            print("findRelevantContent failed:", e)
            return e


async def add_pdf_chunks_to_db(path: str):
    """
    Take all the pdfs at a given file path, chunk and embed them into the vector db
    """

    chunks = chunking(path)

    async with AsyncSessionLocal() as db:
        for i, chunk in enumerate(chunks):
            try:
                resource = ResourceCreate(
                    content=chunk.page_content
                    # metadata=chunk.metadata
                )

                await create_resource(db, resource)

            except Exception as e:
                print(f"Failed to insert chunk {i}: {e}")

    print("Successfully added", len(chunks), "to the vector db.")



async def main():
    """ main """

    path = "../data/"

    # await add_pdf_chunks_to_db(path)
    # await add_embedding_to_db("I like chocolate")
    # await get_similar_vectors_as_text("dessert")
    await close_db()


if __name__ == "__main__":
    asyncio.run(main())
