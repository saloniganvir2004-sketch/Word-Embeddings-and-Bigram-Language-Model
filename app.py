import streamlit as st
import pandas as pd
import plotly.express as px

from src.pipeline import train_language_system

st.set_page_config(
    page_title="Word2Vec Studio",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.stApp {background:#0B1220;color:#E8EEF8}
h1,h2,h3,p,label {color:#E8EEF8!important}
[data-testid="stMetric"] {
    background:#172338;
    border:1px solid #34445D;
    border-radius:12px;
    padding:14px;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Word2Vec Studio")
st.caption("Neural Word Embeddings & Statistical Language Modelling Workbench")

DEFAULT_TEXT = """
artificial intelligence transforms modern technology
machine learning enables computers to learn patterns
natural language processing understands human language
deep learning powers advanced artificial intelligence
word embeddings represent words as numerical vectors
language models predict the next word in a sequence
"""

with st.sidebar:
    st.header("Training Configuration")
    embedding_dim = st.select_slider(
        "Embedding dimensions",
        options=[8, 16, 32, 64, 128],
        value=32
    )
    window_size = st.slider("Context window", 1, 5, 2)
    epochs = st.slider("Training epochs", 10, 300, 100)
    learning_rate = st.slider(
        "Learning rate", 0.001, 0.1, 0.025
    )

text = st.text_area("Training Corpus", DEFAULT_TEXT, height=180)

if st.button("🚀 Train NLP Models", use_container_width=True):
    try:
        with st.spinner("Training Skip-Gram and Bigram models..."):
            result = train_language_system(
                text,
                embedding_dim=embedding_dim,
                window_size=window_size,
                epochs=epochs,
                learning_rate=learning_rate
            )
        st.session_state["model_result"] = result
        st.success("Both models trained successfully.")
    except Exception as exc:
        st.error(str(exc))

if "model_result" in st.session_state:
    result = st.session_state["model_result"]

    tokens = result["tokens"]
    vocabulary = result["token_to_id"]
    bigram = result["bigram"]
    skipgram = result["skipgram"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tokens", len(tokens))
    c2.metric("Vocabulary", len(vocabulary))
    c3.metric("Training pairs", len(result["pairs"]))
    c4.metric("Embedding dimensions", skipgram.embedding_dim)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Bigram Prediction",
        "Word Similarity",
        "Training Analytics",
        "Vocabulary"
    ])

    with tab1:
        st.subheader("Next-word prediction")
        word = st.selectbox("Select a context word", sorted(bigram.vocabulary))
        predictions = bigram.predict_next(word, top_k=10)
        df = pd.DataFrame(predictions, columns=["Next word", "Probability"])
        st.dataframe(df, use_container_width=True)
        fig = px.bar(
            df.head(10), x="Next word", y="Probability",
            title="Bigram Prediction Probabilities"
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Embedding similarity")
        selected = st.selectbox("Choose a word", sorted(vocabulary))
        word_id = vocabulary[selected]
        similar = skipgram.most_similar(word_id, top_k=10)
        similarity_df = pd.DataFrame([
            {"Word": result["id_to_token"][i], "Cosine Similarity": score}
            for i, score in similar
        ])
        st.dataframe(similarity_df, use_container_width=True)
        if not similarity_df.empty:
            fig = px.bar(
                similarity_df, x="Word", y="Cosine Similarity",
                title=f"Words similar to '{selected}'"
            )
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Training loss")
        loss_df = pd.DataFrame({
            "Epoch": range(1, len(skipgram.loss_history) + 1),
            "Loss": skipgram.loss_history
        })
        fig = px.line(loss_df, x="Epoch", y="Loss", title="Skip-Gram Training Loss")
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Held-out Evaluation")

        col1, col2, col3 = st.columns(3)
        col1.metric("Training Sentences", result["train_sentence_count"])
        col2.metric("Test Sentences", result["test_sentence_count"])
        col3.metric("Test Perplexity", f"{result['test_perplexity']:.4f}")

        st.caption("Perplexity is evaluated on held-out test sentences not used to train the bigram model.")

    with tab4:
        vocabulary_df = pd.DataFrame([
            {"Word": word, "Index": index, "Frequency": result["counts"][word]}
            for word, index in vocabulary.items()
        ]).sort_values("Frequency", ascending=False)
        st.dataframe(vocabulary_df, use_container_width=True)

else:
    st.info("Configure the model and click Train NLP Models to begin.")

# Final Word2Vec Studio UI correction
st.markdown("""
<style>
:root { color-scheme: dark; }

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #0B1220 !important;
    color: #E8EEF8 !important;
    font-size: 16px !important;
}

[data-testid="stHeader"] {
    background: #0B1220 !important;
}

[data-testid="stSidebar"] {
    background: #111B2D !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    color: #E3ECF8 !important;
    font-size: 15px !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-size: 19px !important;
    font-weight: 700 !important;
}

[data-testid="stMain"] h1 {
    color: #F4F7FC !important;
    font-size: 38px !important;
    font-weight: 800 !important;
}

[data-testid="stMain"] h2 {
    color: #F0F4FA !important;
    font-size: 27px !important;
}

[data-testid="stMain"] h3 {
    color: #E8EEF8 !important;
    font-size: 21px !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"] {
    color: #DCE6F5 !important;
    font-size: 15px !important;
}

[data-testid="stCaptionContainer"] p {
    color: #AFC0D6 !important;
    font-size: 14px !important;
}

/* Training corpus and text inputs */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input,
[data-baseweb="textarea"] textarea,
[data-baseweb="input"] input {
    background: #F8FAFC !important;
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
    font-size: 15px !important;
    line-height: 1.55 !important;
    border: 1px solid #CBD5E1 !important;
}

[data-baseweb="select"] > div {
    background: #F8FAFC !important;
    color: #172033 !important;
}

[data-baseweb="select"] * {
    color: #172033 !important;
}

/* Train button */
[data-testid="stButton"] button {
    background: #E11D48 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    min-height: 46px !important;
}

[data-testid="stButton"] button:hover {
    background: #BE123C !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #172338 !important;
    border: 1px solid #34445D !important;
    border-radius: 12px !important;
    padding: 14px !important;
}

[data-testid="stMetricLabel"] {
    color: #C2D0E2 !important;
    font-size: 14px !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 27px !important;
}

/* Tabs */
[data-baseweb="tab"] {
    color: #C8D4E5 !important;
    font-size: 14px !important;
}

[data-baseweb="tab"][aria-selected="true"] {
    color: #FF657B !important;
}

/* Tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #111B2D !important;
    color: #E8EEF8 !important;
    border: 1px solid #34445D !important;
    border-radius: 10px !important;
}

/* Charts */
.stPlotlyChart,
.stPlotlyChart .js-plotly-plot,
.stPlotlyChart .plot-container,
.stPlotlyChart .svg-container {
    background: #0B1220 !important;
}

.stPlotlyChart .bg {
    fill: #0B1220 !important;
}

.stPlotlyChart text,
.stPlotlyChart .xtick text,
.stPlotlyChart .ytick text,
.stPlotlyChart .legend text,
.stPlotlyChart .gtitle {
    fill: #E8EEF8 !important;
    color: #E8EEF8 !important;
}
</style>
""", unsafe_allow_html=True)

# Improve information and status message contrast
st.markdown("""
<style>
[data-testid="stAlert"] {
    background: #172B45 !important;
    border: 1px solid #45617F !important;
    border-radius: 10px !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: #F1F5F9 !important;
    -webkit-text-fill-color: #F1F5F9 !important;
    font-size: 15px !important;
}
</style>
""", unsafe_allow_html=True)
