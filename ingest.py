from datetime import datetime
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

import config

# Metadata the embedding should NOT see (noise) / the LLM should NOT see
HIDE_FROM_EMBED = ["file_path", "file_name", "file_type", "file_size",
                   "creation_date", "last_modified_date", "last_accessed_date",
                   "modified_at"]
HIDE_FROM_LLM = ["file_path", "file_name", "file_type", "file_size",
                 "creation_date", "last_modified_date", "last_accessed_date"]


def load_documents():
    root = Path(config.PROJECT_DIR).resolve()
    docs = []
    for tool, entries in config.TOOL_SOURCES.items():
        for entry in entries:
            path = root / entry
            if not path.exists():
                continue
            if path.is_dir():
                reader = SimpleDirectoryReader(
                    input_dir=str(path),
                    recursive=True,
                    required_exts=[".md", ".mdc"],
                    exclude_hidden=False,      # .kiro / .cursor are hidden folders!
                    filename_as_id=True,
                )
            else:
                reader = SimpleDirectoryReader(input_files=[str(path)], filename_as_id=True)

            for doc in reader.load_data():
                f = Path(doc.metadata["file_path"])
                doc.metadata.update({
                    "tool": tool,
                    "file": f.relative_to(root).as_posix(),
                    "modified_at": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds"),
                })
                doc.excluded_embed_metadata_keys = HIDE_FROM_EMBED
                doc.excluded_llm_metadata_keys = HIDE_FROM_LLM
                docs.append(doc)
    print(f"Loaded {len(docs)} documents")
    return docs


def build_nodes(docs):
    # 1) split by markdown headers (keeps header_path), 2) cap the size
    pipeline = IngestionPipeline(transformations=[
        MarkdownNodeParser(),
        SentenceSplitter(chunk_size=512, chunk_overlap=64),
    ])
    nodes = pipeline.run(documents=docs, show_progress=True)
    print(f"Created {len(nodes)} chunks")
    return nodes


def get_vector_store(reset: bool = False) -> PineconeVectorStore:
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    if not pc.has_index(config.INDEX_NAME):
        pc.create_index(
            name=config.INDEX_NAME,
            dimension=config.EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    pinecone_index = pc.Index(config.INDEX_NAME)
    if reset:
        try:
            pinecone_index.delete(delete_all=True, namespace=config.NAMESPACE)
        except Exception:
            pass  # namespace does not exist yet
    return PineconeVectorStore(pinecone_index=pinecone_index, namespace=config.NAMESPACE)


if __name__ == "__main__":
    docs = load_documents()
    nodes = build_nodes(docs)
    store = get_vector_store(reset=True)   # MVP: rebuild from scratch each run
    storage_context = StorageContext.from_defaults(vector_store=store)
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=config.embed_model("search_document"),
        show_progress=True,
    )
    print(f"Indexed {len(nodes)} chunks into {config.INDEX_NAME}/{config.NAMESPACE}")
