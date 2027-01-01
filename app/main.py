
from fastapi import FastAPI

from app.routes.rag_routes import router as rag_router


app = FastAPI(
    title="Gemini RAG Application",
    description="Document Question Answering using Gemini and ChromaDB",
    version="2.0.0"
)


@app.get("/")
def home():

    return {
        "message": "Gemini RAG API is running",
        "status": "success"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# Register RAG routes
app.include_router(rag_router)
