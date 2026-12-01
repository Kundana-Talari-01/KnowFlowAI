from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import engine
from app.api.routes.documents import router as documents_router
from app.api.routes.chat import router as chat_router
from app.api.routes.conversations import router as conversations_router
from app.core.logging_config import configure_chat_diagnostic_logging


configure_chat_diagnostic_logging()

app = FastAPI(
    title="KnowFlow AI",
    description="Enterprise RAG Knowledge Assistant",
    version="1.0.0",
)

app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(conversations_router)

@app.get("/")
def root():
    return {
        "message": "Welcome to KnowFlow AI!",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "KnowFlow AI",
    }


@app.get("/db-health")
def database_health():
    try:
        with engine.connect() as connection:
            db_version = connection.execute(
                text("SELECT version()")
            ).scalar()

            vector_version = connection.execute(
                text("""
                    SELECT extversion
                    FROM pg_extension
                    WHERE extname = 'vector'
                """)
            ).scalar()

        return {
            "database": "connected",
            "postgresql_version": db_version,
            "pgvector_version": vector_version,
        }

    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=500,
            detail="Database connection failed.",
        ) from error
