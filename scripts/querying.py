import os

from dotenv import load_dotenv
from llama_index.core import get_response_synthesizer, Settings, VectorStoreIndex
from llama_index.core.response.pprint_utils import pprint_response
# from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
# from llama_index.llms.openrouter import OpenRouter
from llama_index.vector_stores.milvus import MilvusVectorStore

load_dotenv()


def main():
    # LLM
    llm = Ollama(
        model="gemma3:1b",
        request_timeout=120.0,
        # Manually set the context window to limit memory usage
        context_window=8000,
    )
    # llm = OpenRouter(
    #     api_key=os.getenv("OPENROUTER_API_KEY"),
    #     max_tokens=256,
    #     context_window=4096,
    #     model="qwen/qwen3-max",
    # )
    Settings.llm = llm

    # Embedding
    embed_model = OllamaEmbedding(
        model_name="bge-m3:latest",
        base_url="http://localhost:11434",
        ollama_additional_kwargs={"mirostat": 0},
    )
    Settings.embed_model = embed_model

    # Vector Store
    vector_store = MilvusVectorStore(
        uri=os.getenv("MILVUS_VECTOR_STORE_URI"),
        # token=TOKEN,
        collection_name="mini_squad_v2_dataset",
        dim=1024,  # vector dimension depends on the embedding model
        enable_sparse=True,  # enable the default full-text search using BM25
        overwrite=False,  # drop the collection if it already exists
    )

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
    )

    retriever = VectorIndexRetriever(
        index=index,
        vector_store_query_mode="hybrid",
        similarity_top_k=50,
    )

    response_synthesizer = get_response_synthesizer()

    # Query Engine
    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        # node_postprocessors=[CohereRerank(api_key=os.getenv("COHERE_API_KEY"), top_n=5)],
        node_postprocessors=[FlagEmbeddingReranker(model="BAAI/bge-reranker-v2-m3", top_n=5)],
    )

    response = query_engine.query(
        "Who was the first non-Indian person to live in what is now NYC?",
    )

    pprint_response(response, show_source=True)

if __name__ == "__main__":
    main()
