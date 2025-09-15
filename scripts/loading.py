import os

from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader
from llama_index.core.extractors import TitleExtractor
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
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

    # Vector Store
    vector_store = MilvusVectorStore(
        uri=os.getenv("MILVUS_VECTOR_STORE_URI"),
        # token=TOKEN,
        collection_name="mini_squad_v2_dataset",
        dim=1024,  # vector dimension depends on the embedding model
        enable_sparse=True,  # enable the default full-text search using BM25
        overwrite=True,  # drop the collection if it already exists
    )

    # Ingestion Pipeline
    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=1024, chunk_overlap=200),
            TitleExtractor(),
            embed_model,
        ],
        vector_store=vector_store,
    )

    documents = SimpleDirectoryReader(input_dir="./data/source_files").load_data()

    pipeline.run(documents=documents, show_progress=True)

if __name__ == "__main__":
    main()
