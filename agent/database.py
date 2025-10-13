"""Database operations for feedback storage."""

from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
from uuid import uuid4
import os

Base = declarative_base()


class Feedback(Base):
    """Feedback model."""

    __tablename__ = "feedback"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))
    name = Column(String(255), nullable=True)
    comment = Column(Text, nullable=True)
    stars = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


# Database connection - using SQLite
database_path = os.getenv("DATABASE_PATH", "./feedback.db")
engine = create_engine(f"sqlite:///{database_path}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Initialize database tables."""
    Base.metadata.create_all(bind=engine)


def save_feedback_to_db(stars: int, comment: str | None = None, name: str | None = None) -> str:
    """
    Save feedback to database.

    Args:
        stars: Star rating (1-5)
        comment: Optional comment
        name: Optional user name

    Returns:
        Feedback ID
    """
    db = SessionLocal()
    try:
        feedback = Feedback(stars=stars, comment=comment, name=name)
        db.add(feedback)
        db.commit()
        db.refresh(feedback)
        return str(feedback.id)
    finally:
        db.close()
