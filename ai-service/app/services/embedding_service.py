
import math

from google import genai
from google.genai import types

from app.core.config import settings


# Embedding configuration
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

# Initialize Gemini client
client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)


def generate_embedding(
    text: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[float]:
    """
    Generate a normalized embedding using Gemini.
    """

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIMENSIONS,
        ),
    )

    if not response.embeddings:
        raise ValueError("Gemini returned no embeddings.")

    values = response.embeddings[0].values

    # Convert to float values
    vector = [float(value) for value in values]

    # L2 normalization for 768-dimensional embeddings
    norm = math.sqrt(sum(value * value for value in vector))

    if norm == 0:
        raise ValueError("Received a zero embedding vector.")

    normalized_vector = [
        value / norm for value in vector
    ]

    return normalized_vector
