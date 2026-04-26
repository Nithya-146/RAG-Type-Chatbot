import streamlit as st
import pandas as pd
import time

st.set_page_config(page_title="Chatbot Simulator", page_icon="💬", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e2e8f0;
}
.section-title {
    font-size: 1.5rem; font-weight: 700;
    background: linear-gradient(90deg,#a78bfa,#38bdf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 14px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="section-title">💬 RAG Chatbot Simulator</p>', unsafe_allow_html=True)
st.markdown("Ask a question! I will search the Mock Knowledge Base and provide an answer.")

@st.cache_resource(show_spinner="Loading Knowledge Base...")
def load_kb_for_chat():
    from core.data_gen import load_all_data
    from core.preprocessing import preprocess_kb
    from core.semantics import embed_texts, embed_kb, reset_pipeline
    
    data = load_all_data()
    kb = preprocess_kb(data["kb"])
    
    # We must fit the TF-IDF vocabulary on both the KB and the query space.
    # To keep it simple for the simulator, we fit it on the KB text.
    reset_pipeline()
    embed_texts(kb["embed_text"].tolist())
    kb_embeddings = embed_kb(kb)
    
    return kb, kb_embeddings

kb, kb_embeddings = load_kb_for_chat()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("How do I reset my password?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.spinner("Searching knowledge base..."):
        from core.semantics import embed_queries, cosine_rows, RETRIEVAL_THRESHOLD
        
        # 1. Embed the user's query
        query_emb = embed_queries([prompt])
        
        # 2. Compute similarity against the KB
        sims = cosine_rows(query_emb, kb_embeddings)[0]
        
        # 3. Find the best match
        best_idx = sims.index(max(sims))
        best_sim = sims[best_idx]
        
        time.sleep(0.5) # Add a tiny delay so it feels like a real bot

        # 4. Generate the response
        if best_sim >= RETRIEVAL_THRESHOLD:
            article = kb.iloc[best_idx]
            response = f"**I found an article that might help:** [{article['article_id']}] {article['title']}\n\n> {article['content']}"
        else:
            response = "I'm sorry, I couldn't find any information about that in the knowledge base. Let me escalate this to a human agent."

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(response)
        st.caption(f"Confidence score: {best_sim:.0%}")
        
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response, "score": best_sim})
