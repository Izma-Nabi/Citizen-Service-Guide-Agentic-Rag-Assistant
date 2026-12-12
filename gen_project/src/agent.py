"""
Conversational Citizen Service AI Agent
Part of Track 3: Citizen Service Guide (Option 1) - Part 3

Provides end-to-end RAG reasoning, anti-hallucination guardrails,
source attribution, and multi-backend generation (Google Gemini API + Local Grounded Synthesizer).
"""

import os
import re
import time
from typing import List, Dict, Any, Optional

from src.query_engine import load_retriever
from src.hybrid_retriever import HybridCitizenRetriever, RetrievedChunk


SYSTEM_PROMPT = """You are the official Pakistan Citizen Service Guide AI Assistant.
Your objective is to provide accurate, authoritative, practical, and step-by-step guidance to citizens availing public services (NADRA Identity, Passports, Driving Licenses, Excise, FBR Taxes, Police Certificates, BISP, Sehat Sahulat, and Utilities).

### STRICT GROUNDING & ANTI-HALLUCINATION RULES:
1. ONLY provide facts, fees, procedures, documents, and timelines supported by the provided Citizen Knowledge Base context.
2. ALWAYS cite the official Document ID (e.g. CSG-01), Department, and the official public portal link.
3. If the user query is outside the scope of Pakistan citizen services or not found in the context, politely state that you can only assist with verified public citizen services.
4. Format your answer with clear headers:
   - 📌 **Direct Summary**
   - 📋 **Eligibility & Prerequisites**
   - 📄 **Mandatory Required Documents**
   - 🛠️ **Step-by-Step Procedure (Online & In-Person)**
   - 💰 **Official Fee & Processing Time (SLA)**
   - 🔗 **Official Portal & Helplines**
"""


class CitizenServiceAgent:
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash"):
        self.retriever: HybridCitizenRetriever = load_retriever()
        self.model_name = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.gemini_client = None

        if self.api_key:
            try:
                from google import genai
                self.gemini_client = genai.Client(api_key=self.api_key)
            except Exception as e:
                self.gemini_client = None

    def _is_out_of_domain(self, query: str) -> bool:
        """
        Guardrail check to identify non-civic / nonsensical queries.
        """
        irrelevant_keywords = [
            "alien", "martian", "crypto mining", "hack into", "illegal drugs",
            "cook recipe", "weather on jupiter", "movie review", "celebrity gossip"
        ]
        q_lower = query.lower()
        return any(k in q_lower for k in irrelevant_keywords)

    def _local_grounded_synthesizer(self, query: str, chunks: List[RetrievedChunk]) -> str:
        """
        Deterministic, rule-guided synthesizer that formats verified knowledge base
        chunks into an elegant structured citizen advisory when external LLM API is unset.
        """
        if not chunks:
            return (
                "### 📌 Notice\n\n"
                "I could not find a verified citizen service guide matching your query in the national database. "
                "Please verify your query keywords (e.g. *CNIC renewal, passport urgent fee, driving test, NTN registration, BISP eligibility*)."
            )

        primary_hit = chunks[0]
        related_hits = chunks[1:]

        # Extract fees and timeline mentions if present
        all_text = " ".join([c.text for c in chunks])
        fees = re.findall(r"(?:PKR|USD|Free|Rs\.?)\s*[\d,]+(?:\s*-\s*[\d,]+)?", all_text, re.IGNORECASE)
        days = re.findall(r"\d+\s*(?:to\s*\d+\s*)?(?:working\s*)?(?:days|hours|months|years)", all_text, re.IGNORECASE)

        fee_str = ", ".join(list(dict.fromkeys(fees))[:3]) if fees else "Standard government tariff (Refer to portal)"
        sla_str = ", ".join(list(dict.fromkeys(days))[:2]) if days else "Standard statutory turnaround"

        lines = [
            f"### 📌 Direct Summary",
            f"Guidance for **{primary_hit.doc_title}** ({primary_hit.doc_id}) under **{primary_hit.category}**.",
            f"\n{primary_hit.text}",
            f"\n### 📋 Key Details & Guidance"
        ]

        for idx, hit in enumerate(chunks[:3], start=1):
            lines.append(f"**{hit.section_title}:**")
            lines.append(f"{hit.text}\n")

        lines.extend([
            f"### 💰 Official Fee & Turnaround Schedule",
            f"- **Estimated Fee Range:** {fee_str}",
            f"- **Statutory SLA / Processing:** {sla_str}",
            f"\n### 🔗 Official Portal & Verified Sources",
            f"- **Primary Department Portal:** [{primary_hit.url}]({primary_hit.url})",
            f"- **Document Citations:**"
        ])

        seen_docs = set()
        for c in chunks:
            if c.doc_id not in seen_docs:
                seen_docs.add(c.doc_id)
                lines.append(f"  - `{c.doc_id}`: **{c.doc_title}** ([Official Link]({c.url}))")

        return "\n".join(lines)

    def _call_gemini_llm(self, query: str, context_str: str, chat_history: List[Dict[str, str]] = None) -> str:
        """
        Generates grounded response using official Google GenAI SDK.
        """
        prompt = f"""{SYSTEM_PROMPT}

{context_str}

Citizen User Inquiry:
"{query}"

Please generate a structured, respectful, and authoritative response following the required format.
"""
        response = self.gemini_client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        return response.text

    def answer(self, query: str, top_k: int = 3, category_filter: Optional[str] = None,
               chat_history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        """
        End-to-end RAG reasoning pipeline:
        1. Guardrail validation
        2. Hybrid retrieval (Dense + BM25 + RRF)
        3. LLM synthesis (Gemini or Local Synthesizer)
        4. Structured output delivery
        """
        start_time = time.time()

        # 1. Guardrail Check
        if self._is_out_of_domain(query):
            return {
                "query": query,
                "answer": (
                    "### ⚠️ Query Outside Civic Scope\n\n"
                    "I am the official **Pakistan Citizen Service Guide Assistant**. "
                    "I can only provide guidance regarding government services, such as: "
                    "NADRA CNIC/NICOP, Passports, Driving Licenses, Vehicle Registration, FBR NTN, Police Certificates, "
                    "BISP Kafalat, Sehat Card, and Utility Grievances."
                ),
                "sources": [],
                "latency_ms": round((time.time() - start_time) * 1000, 2),
                "model_used": "guardrail_filter"
            }

        # 2. Hybrid Retrieval
        retrieved_chunks = self.retriever.retrieve(query, top_k=top_k, category_filter=category_filter)

        # 3. Generation
        if self.gemini_client:
            try:
                context_str = self.retriever.build_rag_context(retrieved_chunks)
                answer_text = self._call_gemini_llm(query, context_str, chat_history)
                model_used = f"Google GenAI ({self.model_name})"
            except Exception as e:
                # Fallback to local synthesizer if API quota or connection fails
                answer_text = self._local_grounded_synthesizer(query, retrieved_chunks)
                model_used = f"Local Grounded Synthesizer (API Fallback: {str(e)[:40]}...)"
        else:
            answer_text = self._local_grounded_synthesizer(query, retrieved_chunks)
            model_used = "Local Grounded Synthesizer (Zero-Dependency)"

        latency = round((time.time() - start_time) * 1000, 2)

        return {
            "query": query,
            "answer": answer_text,
            "sources": [c.to_dict() for c in retrieved_chunks],
            "latency_ms": latency,
            "model_used": model_used
        }


if __name__ == "__main__":
    agent = CitizenServiceAgent()
    sample_query = "What is the fee and process for an urgent 10 year passport in Pakistan?"
    print(f"\n[USER QUERY]: {sample_query}\n" + "=" * 70)
    res = agent.answer(sample_query)
    print(res["answer"])
    print("\n" + "-" * 70)
    print(f"Latency: {res['latency_ms']} ms | Model: {res['model_used']}")
