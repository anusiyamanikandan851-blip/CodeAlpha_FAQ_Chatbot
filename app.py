import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="CodeAlpha AI Assistant",
    page_icon="🤖",
    layout="centered"
)

# -------------------------------------------------
# Custom CSS
# -------------------------------------------------
st.markdown("""
<style>

.main{
    padding-top:20px;
}

.block-container{
    padding-top:2rem;
}

.title{
    text-align:center;
    color:#4CAF50;
    font-size:50px;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:#B0B0B0;
    font-size:18px;
    margin-bottom:30px;
}

.answer-box{
    background:#1E1E1E;
    padding:20px;
    border-radius:15px;
    border-left:5px solid #4CAF50;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
    font-size:15px;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Load FAQ Dataset
# -------------------------------------------------
faq_data = pd.read_csv("faq.csv")

# -------------------------------------------------
# Create TF-IDF Model
# -------------------------------------------------
vectorizer = TfidfVectorizer()

question_vectors = vectorizer.fit_transform(
    faq_data["Question"]
)

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/4712/4712027.png",
        width=120
    )

    st.title("CodeAlpha")

    st.markdown("### 🤖 AI FAQ Chatbot")

    st.divider()

    st.success("Project Status")

    st.markdown("✅ Streamlit")

    st.markdown("✅ Pandas")

    st.markdown("✅ TF-IDF")

    st.markdown("✅ Cosine Similarity")

    st.divider()

    st.info(f"📚 Total FAQs : {len(faq_data)}")

    st.info("🧠 NLP Enabled")

    st.info("⚡ AI Powered")

    st.divider()

    st.subheader("Technologies")

    st.markdown("""
- Python
- Streamlit
- Pandas
- Scikit-Learn
- NLP
- TF-IDF
- Cosine Similarity
""")

    st.divider()

    st.caption("Developed by Anusuya Devi M")

# -------------------------------------------------
# Main Header
# -------------------------------------------------
st.markdown(
    "<div class='title'>🤖 CodeAlpha AI Assistant</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Ask anything related to Python, AI, Machine Learning, Git, Databases and more.</div>",
    unsafe_allow_html=True
)

st.divider()
# -------------------------------------------------
# User Question
# -------------------------------------------------

st.subheader("💬 Ask Your Question")

user_question = st.text_input(
    "Type your question here...",
    placeholder="Example: What is Python?"
)

if st.button("🚀 Ask AI"):

    if user_question.strip() == "":
        st.warning("⚠ Please enter a question.")

    else:

        # Convert user question into vector
        user_vector = vectorizer.transform([user_question])

        # Compare with all FAQ questions
        similarity_scores = cosine_similarity(
            user_vector,
            question_vectors
        )

        # Find best match
        best_match_index = similarity_scores.argmax()

        # Confidence Score
        confidence = similarity_scores[0][best_match_index]

        st.divider()

        # -------------------------------------------------
        # Display Result
        # -------------------------------------------------

        if confidence >= 0.30:

            st.success("✅ Best Match Found")

            st.markdown("### 🤖 AI Response")

            st.markdown(
                f"""
<div class="answer-box">

{faq_data.iloc[best_match_index]["Answer"]}

</div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            st.markdown("### 📊 Confidence Score")

            st.progress(float(confidence))

            st.write(f"**Confidence : {confidence*100:.2f}%**")

            st.write("")

            st.markdown("### 🎯 Matched Question")

            st.info(
                faq_data.iloc[best_match_index]["Question"]
            )

        else:

            st.error(
                "❌ Sorry! I couldn't find a relevant answer."
            )

            st.info(
                "Try asking a different question."
            )
            # -------------------------------------------------
# Suggested Questions
# -------------------------------------------------

st.divider()

st.subheader("💡 Try These Sample Questions")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
- What is Python?
- What is AI?
- What is Machine Learning?
- What is Deep Learning?
- What is NLP?
""")

with col2:
    st.markdown("""
- What is Streamlit?
- What is Pandas?
- What is Git?
- What is GitHub?
- How do I install Python?
""")

# -------------------------------------------------
# About Project
# -------------------------------------------------

st.divider()

with st.expander("ℹ️ About This Project"):

    st.write("""
This AI-powered FAQ Chatbot was developed using **Python**, **Streamlit**, and **Natural Language Processing (NLP)**.

### Features

- 🤖 AI-powered FAQ Matching
- 📚 CSV Knowledge Base
- 🧠 TF-IDF Vectorization
- 📊 Cosine Similarity
- ⚡ Fast Responses
- 💬 Interactive User Interface

### Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-Learn
- NLP
- TF-IDF
- Cosine Similarity
""")

# -------------------------------------------------
# FAQ Dataset Preview
# -------------------------------------------------

st.divider()

with st.expander("📚 View FAQ Dataset"):

    st.dataframe(
        faq_data,
        width="stretch"
    )

# -------------------------------------------------
# Footer
# -------------------------------------------------

st.divider()

st.markdown(
    """
<div class="footer">

❤️ Built with Python + Streamlit + NLP

<br><br>

Developed by <b>Anusuya Devi M</b>

</div>
""",
    unsafe_allow_html=True
)