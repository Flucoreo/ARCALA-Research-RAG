"""
Create the database connection
"""

import os
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import event
from pgvector.asyncpg import register_vector
from dotenv import load_dotenv


load_dotenv()
DATABASE_URL = os.environ["DATABASE_URL"]

engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    future=True,
)

AsyncSessionLocal = sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

async def get_db() -> AsyncSession:
    """ get a connection to the vector db """
    async with AsyncSessionLocal() as session:
        yield session

async def close_db():
    """ close a connection to the vector db """
    await engine.dispose()

engine = create_async_engine(
    DATABASE_URL,
    echo=False,
)

@event.listens_for(engine.sync_engine, "connect")
def connect(dbapi_connection, connection_record):
    """ Ensure the db connection can handle vector types """
    dbapi_connection.run_sync(register_vector)
