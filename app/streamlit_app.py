import requests
import streamlit as st, os


#API_URL = "http://api:8000/ask"

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000/ask",
)


st.set_page_config(
    page_title="Engineering RAG Assistant",
    page_icon="📄",
)

st.title("Engineering RAG Assistant")

question = st.text_input(
    "Ask a question about the engineering document"
)

top_k = st.slider(
    "Number of retrieved chunks",
    min_value=1,
    max_value=22,
    value=10,
)

if st.button("Ask"):
    if not question.strip():
        st.warning("Enter a question.")
    else:
        with st.spinner("Searching documents..."):
            try:
                response = requests.post(
                    API_URL,
                    json={
                        "question": question,
                        "top_k": top_k,
                    },
                    timeout=180,
                )
                response.raise_for_status()
                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                st.subheader("Sources")
                for source in result["sources"]:
                    st.write(
                        f'{source["rank"]}. '
                        f'{source["source"]}, '
                        f'page {source["page"]}, '
                        f'similarity {source["similarity"]:.4f}'
                    )

            except requests.RequestException as error:
                st.error(f"API error: {error}")
