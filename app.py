# app.py
import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.chains import RetrievalQA
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# Ensure NLTK downloads
nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()

DB_DIR = "chroma_db"

# Initialize LLM + embeddings
llm = ChatOllama(model="llama3")   # requires Ollama + llama3 pulled locally
embedding = OllamaEmbeddings(model="nomic-embed-text")

# Load vector store
vectorstore = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embedding
)

# Create retriever + QA pipeline
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# ---------------- Sentiment Analysis ----------------
NEGATIVE_KEYWORDS = ["angry", "bad", "frustrating", "hate", "upset", "useless", "worst", "annoyed", "issue", "problem", "fail", "not working", "nope"]
POSITIVE_KEYWORDS = ["thanks", "thank you", "solved", "great", "awesome", "perfect", "good", "excellent", "love"]

def keyword_override(text: str):
    """Check for strong sentiment keywords before falling back to model"""
    text_lower = text.lower()
    if any(word in text_lower for word in NEGATIVE_KEYWORDS):
        return "negative"
    if any(word in text_lower for word in POSITIVE_KEYWORDS):
        return "positive"
    return None

def get_sentiment(text):
    # First check for keyword overrides
    override = keyword_override(text)
    if override:
        return override

    # Fall back to VADER
    scores = sia.polarity_scores(text)
    if scores["compound"] >= 0.05:
        return "positive"
    elif scores["compound"] <= -0.05:
        return "negative"
    else:
        return "neutral"

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="AI Support Chatbot", page_icon="🤖")
st.title("🤖 AI-driven Customer Support Chatbot")

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "neg_streak" not in st.session_state:
    st.session_state.neg_streak = 0

# Chat input
user_input = st.chat_input("Ask your support question...")

if user_input:
    # Save user message
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Detect sentiment
    sentiment = get_sentiment(user_input)

    if sentiment == "negative":
        st.session_state.neg_streak += 1
    else:
        st.session_state.neg_streak = 0  # reset if not negative

    # Escalation logic
    if st.session_state.neg_streak >= 2:
        bot_reply = (
            "😟 I can sense your continued frustration. "
            "I'm escalating this issue to a human support agent.\n\n"
            "👉 Please contact **+91 8645232358** or email **csg@gmail.com**.\n\n"
            "I've also logged your case for follow-up."
        )
        st.session_state.neg_streak = 0  # reset after escalation

    elif sentiment == "positive":
        bot_reply = (
            "😊 I'm glad to hear that! "
            "It looks like things are going well. "
            "Is there anything else I can assist you with?"
        )

    else:  # normal query handling
        result = qa_chain.invoke({"query": user_input})
        bot_reply = result["result"]
        sources = result.get("source_documents", [])

        if sources:
            bot_reply += "\n\n**Sources:**"
            for doc in sources:
                src = doc.metadata.get("source", "unknown")
                row = doc.metadata.get("row", "?")
                snippet = doc.page_content[:120] + "..."
                bot_reply += f"\n- {src} (row {row}): {snippet}"

    # Save bot reply
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})

# Display messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])
