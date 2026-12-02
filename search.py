from llama_index.core import PromptTemplate, VectorStoreIndex
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.response_synthesizers import ResponseMode, get_response_synthesizer
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

import config


def load_index() -> VectorStoreIndex:
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    store = PineconeVectorStore(pinecone_index=pc.Index(config.INDEX_NAME), namespace=config.NAMESPACE)
    return VectorStoreIndex.from_vector_store(store, embed_model=config.embed_model("search_query"))


index = load_index()
retriever = index.as_retriever(similarity_top_k=8)   # fetch wide...
cutoff = SimilarityPostprocessor(similarity_cutoff=0.25)

try:  # ...then rerank narrow (optional package)
    from llama_index.postprocessor.cohere_rerank import CohereRerank
    reranker = CohereRerank(api_key=config.COHERE_API_KEY, model="rerank-multilingual-v3.0", top_n=4)
except ImportError:
    reranker = None


def postprocess(nodes, query: str):
    nodes = cutoff.postprocess_nodes(nodes)
    if reranker and nodes:
        nodes = reranker.postprocess_nodes(nodes, query_str=query)
    return nodes[:4]


QA_TEMPLATE = PromptTemplate(
    """You answer questions about the documentation (md files) that AI coding tools
keep for a software project. Each context block starts with metadata:
tool, file, header_path, modified_at.

Rules:
- Use ONLY the context. If the answer is not there, say you don't know.
- Answer in the same language as the question.
- After each fact cite the source like [tool · file].
- If two sources conflict, prefer the later modified_at and say so.

Context:
{context_str}

Question: {query_str}
Answer:"""
)

synthesizer = get_response_synthesizer(
    llm=config.llm,
    text_qa_template=QA_TEMPLATE,
    response_mode=ResponseMode.COMPACT,
)
