import os
import json
from pydantic import HttpUrl
from dataclasses import dataclass
from typing import TypedDict, List, Dict
from qdrant_client.http import models
from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import QdrantClient
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

os.environ["OPENAI_API_KEY"] = "local"

@dataclass
class ComplianceContext:
    client: QdrantClient
    dense_encoder: TextEmbedding
    sparse_encoder: SparseTextEmbedding
    reranker: TextCrossEncoder
    collection_name: str
    top_k_dense: int # 20
    top_k_sparse: int # 20
    top_k_fusion: int # 10
    top_k_final: int # 6

class ComplianceState(TypedDict, total = False):
    query: str # user's query
    candidates: List[Dict] # candidate documents returned by hybrid search
    final: List[Dict] # final documents returned after reranking
    response: str # model's final response

class ComplianceGraph:
    def __init__(self, url: HttpUrl) -> None:
        self.llm = ChatOpenAI(
            openai_api_base = url,
            extra_body = {
                "chat_template_kwargs": {"enable_thinking": False}
            }
        )
        self.build()

    def build(self) -> None:
        workflow = StateGraph(ComplianceState)
        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("rerank", self.rerank)
        workflow.add_node("analyze", self.analyze)
        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", "analyze")
        workflow.add_edge("analyze", END)
        self.compliance_graph = workflow.compile()

    async def retrieve(
        self,
        state: ComplianceState, 
        runtime: Runtime[ComplianceContext]
    ) -> ComplianceState:
        """
        Step #1
        Performs a hybrid search retrieval using dense and sparse embeddings.

        method encodes the query from the state, executes a multi-vector 
        prefetch (dense + sparse) against the vector database, and merges 
        results using Reciprocal Rank Fusion (RRF).

        *top_k_fusion* candidates are stored in state["candidates"]
        """
        client = runtime.context.client
        dense_encoder = runtime.context.dense_encoder
        sparse_encoder = runtime.context.sparse_encoder
        collection_name = runtime.context.collection_name
        dense_vector = list(dense_encoder.embed([state["query"]]))[0].tolist()
        sparse_vector = list(sparse_encoder.embed([state["query"]]))[0]
        results = await client.query_points(
            collection_name=collection_name,
            prefetch=[
                # Dense Prefetch
                models.Prefetch(
                    query=dense_vector, 
                    using="dense", 
                    limit=runtime.context.top_k_dense
                ),
                # Sparse Prefetch 
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vector.indices.tolist(),
                        values=sparse_vector.values.tolist()
                    ), 
                    using="sparse", 
                    limit=runtime.context.top_k_sparse
                ),
            ],
            # Combine the two lists using RRF
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=runtime.context.top_k_fusion
        )
        return {"candidates": [res.payload for res in results.points]}
    
    async def rerank(
        self,
        state: ComplianceState,
        runtime: Runtime[ComplianceContext]
    ) -> ComplianceState:
        """
        Step #2
        Reranks retrieved candidates using a cross-encoder model for refined relevance.

        This method takes the initial candidates, extracts their text content, 
        and computes precise relevance scores against the user query. It then 
        sorts and truncates the list to return the most relevant documents.

        *top_k_final* docs are stored in state["final"]
        """
        query = state["query"]
        docs = state["candidates"] 
        reranker = runtime.context.reranker

        if not docs:
            return {"documents": []}

        passages = [d.get("vector_text", "") for d in docs]

        scores = list(reranker.rerank(query, passages))

        scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        top_docs = [d for d, _ in scored_docs[:runtime.context.top_k_final]]

        return {"final": top_docs}

    async def analyze(
        self, 
        state: ComplianceState,
        runtime: Runtime[ComplianceContext]
    ) -> ComplianceState:
        """
        Step #3
        Generates a regulatory-compliant response using the reranked documents as context.

        This method formats the retrieved context into a structured prompt, 
        adopts a pharmaceutical expert persona, and invokes the LLM to synthesize 
        an answer based strictly on the provided reference material.

        LLM's final response stored in state["response"]
        """
        context_text = "\n\n".join([json.dumps(doc) for doc in state["final"]])
        system_text = (
            "ROLE:\nYou are a pharmaceutical regulatory expert.\n\n"
            "TASK:\nYou must respond to the user's inquiry using the relevant REFERENCE documents below.\n\n"
            "REFERENCE:\n{context}"
        )
        system_text = system_text.format(context = context_text)
        response = await self.llm.ainvoke(
            [
                SystemMessage(content = system_text),
                HumanMessage(content = state["query"])
            ]
        )
        if response:
            return {"response": response.content}