"""
rag_pipeline.py
---------------
The RAG logic: retrieve relevant chunks, build a prompt, ask the local LLM.

Flow for one question:
    question -> vector search -> context text -> prompt -> Llama 3.2 -> answer + sources
"""

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from vector_store import VectorStoreManager

LLM_MODEL = "llama3.2:3b"
DEFAULT_TOP_K = 4

# The exact sentence the model must use when the documents lack the answer.
NOT_FOUND_MESSAGE = "I could not find the answer to this question in the uploaded documents."

SYSTEM_PROMPT = f"""You are a careful assistant that answers questions using ONLY the context below.

Rules:
1. Use only facts that appear in the context. Do not use outside knowledge.
2. If the context does not contain the answer, reply with exactly this sentence and nothing else:
   "{NOT_FOUND_MESSAGE}"
3. Do not guess or invent details, numbers, names or dates.
4. Keep the answer clear and concise.

Context:
{{context}}"""

prompt_template = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)


@dataclass
class Source:
    """One citation: which PDF and which page."""
    file_name: str
    page: int
    snippet: str


@dataclass
class RAGAnswer:
    """What the pipeline returns for a question."""
    answer: str
    sources: list[Source] = field(default_factory=list)


class RAGPipeline:
    """Connects the vector store with the local LLM."""

    def __init__(self, vector_manager: VectorStoreManager, model_name: str = LLM_MODEL,
                 top_k: int = DEFAULT_TOP_K, temperature: float = 0.0):
        self.vector_manager = vector_manager
        self.top_k = top_k
        # temperature=0 makes answers focused and less "creative" (fewer hallucinations)
        self.llm = ChatOllama(model=model_name, temperature=temperature)
        self.chain = prompt_template | self.llm | StrOutputParser()

    @staticmethod
    def build_context(results: list[tuple[Document, float]]) -> str:
        """Join retrieved chunks into one text block, labelled with their source."""
        parts = []
        for document, _distance in results:
            label = f"[Source: {document.metadata.get('source')}, page {document.metadata.get('page')}]"
            parts.append(f"{label}\n{document.page_content}")
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def build_sources(results: list[tuple[Document, float]]) -> list[Source]:
        """Create unique (file, page) citations from the retrieved chunks."""
        seen: set[tuple[str, int]] = set()
        sources: list[Source] = []
        for document, _distance in results:
            key = (document.metadata.get("source", "unknown"), document.metadata.get("page", 0))
            if key in seen:
                continue
            seen.add(key)
            snippet = document.page_content[:250].replace("\n", " ")
            sources.append(Source(file_name=key[0], page=key[1], snippet=snippet))
        return sources

    def ask(self, question: str) -> RAGAnswer:
        """Answer a question using the indexed documents."""
        question = question.strip()
        if not question:
            return RAGAnswer(answer="Please type a question.")
        if not self.vector_manager.is_ready:
            return RAGAnswer(answer="Please upload and process at least one PDF first.")

        results = self.vector_manager.search(question, top_k=self.top_k)
        if not results:
            return RAGAnswer(answer=NOT_FOUND_MESSAGE)

        context = self.build_context(results)
        try:
            answer_text = self.chain.invoke({"context": context, "question": question}).strip()
        except Exception as error:
            return RAGAnswer(
                answer=("The language model could not respond. Make sure Ollama is running "
                        f"and the model is downloaded. Details: {error}")
            )

        # If the model says the answer is missing, don't show misleading citations.
        if NOT_FOUND_MESSAGE.lower().rstrip(".") in answer_text.lower():
            return RAGAnswer(answer=NOT_FOUND_MESSAGE)

        return RAGAnswer(answer=answer_text, sources=self.build_sources(results))
