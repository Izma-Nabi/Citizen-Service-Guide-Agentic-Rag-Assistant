"""LangGraph AskAgent with routing, tools, retrieval, CRAG and verification."""

import time
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent import CitizenServiceAgent
from src.chroma_retriever import ChromaCitizenRetriever
from src.civic_tools import infer_and_run_tools
from src.corrective_rag import grade_retrieval, rewrite_query


class AskAgentState(TypedDict, total=False):
    query: str
    category_filter: Optional[str]
    route: str
    rewritten_query: str
    retrieved_chunks: List[Any]
    tool_results: Dict[str, Any]
    relevance: Dict[str, Any]
    answer: str
    verified: bool
    retry_count: int
    trace: List[str]


class AgenticCitizenServiceAgent:
    MAX_RETRIES = 2

    def __init__(self):
        self.retriever = ChromaCitizenRetriever()
        self.synthesizer = CitizenServiceAgent()
        self.graph = self._build_graph()

    @staticmethod
    def _is_out_of_scope(query: str) -> bool:
        q = query.lower()
        civic = ["cnic", "nicop", "b-form", "child registration", "frc", "passport", "driving", "learner", "license", "vehicle",
                 "ntn", "tax", "domicile", "certificate", "bisp", "sehat", "electricity",
                 "gas", "complaint", "nadra", "police", "protector", "citizen service"]
        obvious_other = ["recipe", "jupiter", "celebrity", "movie review", "crypto price", "hack"]
        return any(x in q for x in obvious_other) or not any(x in q for x in civic)

    def _router(self, state: AskAgentState) -> AskAgentState:
        query = state["query"]
        if self._is_out_of_scope(query):
            route = "out_of_scope"
        else:
            route = "tools_and_retrieval" if infer_and_run_tools(query) else "retrieval"
        return {"route": route, "trace": list(state.get("trace", [])) + ["router"],
                "retry_count": 0}

    def _tools(self, state: AskAgentState) -> AskAgentState:
        return {"tool_results": infer_and_run_tools(state["query"]),
                "trace": list(state.get("trace", [])) + ["tool_agent"]}

    def _retrieve(self, state: AskAgentState) -> AskAgentState:
        query = state.get("rewritten_query") or state["query"]
        chunks = self.retriever.retrieve(query, top_k=5, category_filter=state.get("category_filter"))
        return {"retrieved_chunks": chunks, "relevance": grade_retrieval(state["query"], chunks),
                "trace": list(state.get("trace", [])) + ["retrieval_agent", "crag_relevance_grader"]}

    def _correct(self, state: AskAgentState) -> AskAgentState:
        retry = state.get("retry_count", 0) + 1
        return {"retry_count": retry, "rewritten_query": rewrite_query(state["query"], retry),
                "trace": list(state.get("trace", [])) + [f"crag_query_rewrite_{retry}"]}

    def _answer(self, state: AskAgentState) -> AskAgentState:
        chunks = state.get("retrieved_chunks", [])
        text = self.synthesizer._local_grounded_synthesizer(state["query"], chunks)
        tools = state.get("tool_results", {})
        if tools:
            lines = ["### Calculator results"]
            fee = tools.get("fee_calculator")
            if fee and fee.get("ok"):
                lines.append(f"- Verified fee: PKR {fee['unit_fee_pkr']:,} x {fee['quantity']} = "
                             f"**PKR {fee['total_fee_pkr']:,}** [{fee['source_doc_id']}]")
            processing = tools.get("processing_date_calculator")
            if processing and processing.get("ok"):
                lines.append(f"- Estimated completion: **{processing['estimated_date_display']}** "
                             f"after {processing['days']} {processing['day_type']}. {processing['note']}")
            text = "\n".join(lines) + "\n\n" + text
        return {"answer": text, "trace": list(state.get("trace", [])) + ["answer_agent"]}

    def _verify(self, state: AskAgentState) -> AskAgentState:
        relevant = bool(state.get("relevance", {}).get("relevant"))
        chunks = state.get("retrieved_chunks", [])
        verified = relevant and bool(chunks) and bool(chunks[0].doc_id and chunks[0].url)
        return {"verified": verified,
                "trace": list(state.get("trace", [])) + ["verifier_agent"]}

    @staticmethod
    def _safe_refusal(state: AskAgentState) -> AskAgentState:
        return {"answer": "### Query outside the verified corpus\n\nI could not find this in the Pakistan citizen-service knowledge base. I can help with the 30 covered services, including NADRA, passports, driving licences, tax registration, police certificates, welfare programmes and utility connections.",
                "retrieved_chunks": [], "verified": True,
                "trace": list(state.get("trace", [])) + ["safe_refusal"]}

    def _after_retrieval(self, state: AskAgentState) -> str:
        if state.get("relevance", {}).get("relevant") or state.get("retry_count", 0) >= self.MAX_RETRIES:
            return "answer"
        return "correct"

    def _build_graph(self):
        graph = StateGraph(AskAgentState)
        for name, fn in [("router", self._router), ("tool_agent", self._tools),
                         ("retrieval_agent", self._retrieve), ("corrective_query", self._correct),
                         ("answer_agent", self._answer), ("verifier_agent", self._verify),
                         ("safe_refusal", self._safe_refusal)]:
            graph.add_node(name, fn)
        graph.add_edge(START, "router")
        graph.add_conditional_edges("router", lambda s: s["route"], {
            "out_of_scope": "safe_refusal", "tools_and_retrieval": "tool_agent",
            "retrieval": "retrieval_agent"})
        graph.add_edge("tool_agent", "retrieval_agent")
        graph.add_conditional_edges("retrieval_agent", self._after_retrieval,
                                    {"answer": "answer_agent", "correct": "corrective_query"})
        graph.add_edge("corrective_query", "retrieval_agent")
        graph.add_edge("answer_agent", "verifier_agent")
        graph.add_conditional_edges("verifier_agent", lambda s: "end" if s.get("verified") else "refuse",
                                    {"end": END, "refuse": "safe_refusal"})
        graph.add_edge("safe_refusal", END)
        return graph.compile()

    def answer(self, query: str, top_k: int = 5,
               category_filter: Optional[str] = None, **_: Any) -> Dict[str, Any]:
        start = time.time()
        result = self.graph.invoke({"query": query, "category_filter": category_filter,
                                    "trace": [], "retry_count": 0})
        chunks = result.get("retrieved_chunks", [])[:max(3, min(top_k, 5))]
        return {"query": query, "answer": result.get("answer", "No verified answer was produced."),
                "sources": [c.to_dict() for c in chunks], "tool_results": result.get("tool_results", {}),
                "verified": result.get("verified", False), "retry_count": result.get("retry_count", 0),
                "trace": result.get("trace", []), "latency_ms": round((time.time() - start) * 1000, 2),
                "model_used": "LangGraph + Chroma MiniLM + Corrective RAG"}

    def export_mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()


if __name__ == "__main__":
    agent = AgenticCitizenServiceAgent()
    print(agent.answer("What is the 42-day learner permit rule and fee?")["answer"])
