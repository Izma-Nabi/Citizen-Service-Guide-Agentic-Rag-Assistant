"""
Streamlit Web Interface for Citizen Service Guide
Part of Track 3: Citizen Service Guide (Option 1) - Part 3

Run with: streamlit run streamlit_app.py
"""

import streamlit as st
from src.agentic_rag import AgenticCitizenServiceAgent

st.set_page_config(
    page_title="Pakistan Citizen Service Guide AI",
    page_icon="🇵🇰",
    layout="wide"
)

# Custom header
st.title("🇵🇰 Pakistan Citizen Service Guide AI Assistant")
st.caption("Track 3 (Option 1) • Grounded RAG Knowledge Base of 30 Official Citizen Charters")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings & Filter")
    category = st.selectbox(
        "Filter by Civic Category",
        [
            "All Categories",
            "Civil Identity & Registration",
            "Travel & Passports",
            "Transport & Driving Licensing",
            "Excise & Vehicle Administration",
            "Taxation & Revenue",
            "Local Governance & Civil Status",
            "Public Safety & Police Services",
            "Social Welfare & Healthcare",
            "Public Utilities & Consumer Grievances",
            "Overseas Employment & Immigration"
        ]
    )
    cat_filter = None if category == "All Categories" else category

    st.markdown("---")
    st.subheader("📚 Corpus Overview")
    st.write("- **Total Verified Guides:** 30 Charters")
    st.write("- **Retrieval Engine:** Chroma + all-MiniLM-L6-v2")
    st.write("- **Orchestration:** LangGraph + Corrective RAG")
    st.write("- **Tools:** Fee and processing-date calculators")

    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# Initialize session state
if "agent" not in st.session_state:
    st.session_state.agent = AgenticCitizenServiceAgent()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Assalam-o-Alaikum! I am your **Citizen Service Guide AI Assistant**. Ask me about fees, required documents, step-by-step procedures, or official portals for any public service in Pakistan (NADRA, Passports, Driving License, Taxes, BISP, Sehat Card, etc.)."
        }
    ]

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Ask a citizen service question (e.g. How to renew CNIC online?)..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching official knowledge base..."):
            res = st.session_state.agent.answer(prompt, top_k=3, category_filter=cat_filter)
            content = res["answer"]
            
            # Append citation block
            if res.get("sources"):
                content += "\n\n---\n**📚 Grounded Official Sources:**\n"
                seen = set()
                for s in res["sources"]:
                    if s["doc_id"] not in seen:
                        seen.add(s["doc_id"])
                        content += f"- `{s['doc_id']}`: **{s['doc_title']}** ([Official Portal]({s['url']}))\n"
            
            st.markdown(content)
            st.caption(
                f"Latency: {res['latency_ms']} ms | Engine: {res['model_used']} | "
                f"Retries: {res.get('retry_count', 0)} | Verified: {res.get('verified', False)}"
            )
            st.session_state.messages.append({"role": "assistant", "content": content})
