# Standard library imports
import logging
from typing import List, Dict, Any, Callable

# Third-party imports
from openai import OpenAI

# Local imports
from .variables import OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL

# Configure logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

# Type aliases
Embedding = List[float]
Embeddings = List[Embedding]
TextList = List[str]
Metadata = Dict[str, Any]
MetadataList = List[Metadata]

# Initialize OpenAI client
try:
    _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    _OPENAI_AVAILABLE = True
except Exception as e:
    logger.warning(f"Failed to initialize OpenAI client: {e}")
    _OPENAI_AVAILABLE = False
    _openai_client = None


def init_embedding_model(
    model_name: str = OPENAI_EMBEDDING_MODEL,
) -> Callable[[TextList], Embeddings]:
    """
    Initialize and return an embedding function using the specified model.

    Args:
        model_name: Name of the OpenAI embedding model to use

    Returns:
        Callable that takes a list of texts and returns their embeddings

    Raises:
        RuntimeError: If OpenAI client is not available
    """
    if not _OPENAI_AVAILABLE:
        raise RuntimeError(
            "OpenAI client is not available. Check your API key and installation."
        )

    def embed_fn(texts: TextList) -> Embeddings:
        """
        Generate embeddings for a list of texts using the specified model.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors, one per input text

        Raises:
            ValueError: If no texts are provided
            RuntimeError: If embedding generation fails
        """
        if not texts:
            return []

        if not isinstance(texts, list):
            raise ValueError("Input must be a list of strings")

        try:
            response = _openai_client.embeddings.create(model=model_name, input=texts)
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise RuntimeError(f"Failed to generate embeddings: {e}")

    return embed_fn
