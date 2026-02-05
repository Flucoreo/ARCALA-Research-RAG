"""
Define the models that describe how vector db is setup
"""

from sqlalchemy import (
    Column,
    String,
    Text,
    TIMESTAMP,
    ForeignKey,
    Index,
    func,
)
from sqlalchemy.orm import declarative_base, relationship
from pgvector.sqlalchemy import Vector
from nanoid import generate


Base = declarative_base()

def nanoid():
    """
    Create a unique id for each resource in the vector db
    """
    return generate(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789",
        size=21,
    )


class Resource(Base):
    """
    Model for the resource table in the vector db
    """
    __tablename__ = "resources"

    id = Column(
        String(191),
        primary_key=True,
        default=nanoid,
    )

    content = Column(Text, nullable=False)

    created_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updated_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    embeddings = relationship(
        "Embedding",
        back_populates="resource",
        cascade="all, delete-orphan",
    )


class Embedding(Base):
    """
    Model for the embeddings table in the vector db
    """
    __tablename__ = "embeddings"

    id = Column(
        String(191),
        primary_key=True,
        default=nanoid,
    )

    resource_id = Column(
        String(191),
        ForeignKey("resources.id", ondelete="CASCADE"),
        nullable=False,
    )

    content = Column(Text, nullable=False)

    embedding = Column(
        Vector(1024),
        nullable=False,
    )

    resource = relationship(
        "Resource",
        back_populates="embeddings",
    )


# HNSW index for cosine similarity
Index(
    "embedding_index",
    Embedding.embedding,
    postgresql_using="hnsw",
    postgresql_ops={
        "embedding": "vector_cosine_ops",
    },
)
