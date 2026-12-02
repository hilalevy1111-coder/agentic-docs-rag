import os
from dotenv import load_dotenv

load_dotenv()

from netfree_unstrict_ssl import unstrict_ssl
unstrict_ssl()

from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere


def require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is missing from .env")
    return value


COHERE_API_KEY = require("COHERE_API_KEY")
PINECONE_API_KEY = require("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

PROJECT_DIR = os.getenv("PROJECT_DIR", "../demo-project")

INDEX_NAME = "agentic-docs"
NAMESPACE = "md-docs"
EMBED_MODEL = "embed-multilingual-v3.0"
EMBED_DIM = 1024
KNOWLEDGE_FILE = "data/knowledge.json"

TOOL_SOURCES = {
    "claude_code": ["CLAUDE.md", ".claude", "docs"],
    "copilot": [".github/copilot-instructions.md", ".github/instructions", ".github/prompts"],
}


def embed_model(input_type: str) -> CohereEmbedding:
    return CohereEmbedding(
        api_key=COHERE_API_KEY,
        model_name=EMBED_MODEL,
        input_type=input_type,
    )


llm = Cohere(api_key=COHERE_API_KEY, model="command-a-03-2025", temperature=0.1)
