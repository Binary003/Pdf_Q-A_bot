from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore

st.set_page_config(page_title="Document Q&A ChatBot", page_icon="📄")
st.subheader("Document Q&A ChatBot - Ask Anything")

# ---------- Cached resources (created once, reused across reruns) ----------

@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-flash-lite-latest")


@st.cache_resource
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")


def extract_text(answer_content):
    """Handle both plain-string and list-of-blocks response formats."""
    if isinstance(answer_content, str):
        return answer_content
    return "".join(
        block["text"] for block in answer_content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def document_processing(path):
    """Load, split, and embed a PDF. Returns a vector store."""
    loader = PyPDFLoader(path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(docs)

    vector_db = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=get_embeddings()
    )
    return vector_db


def answer_question(vector_db, query, k=4):
    """Retrieve relevant chunks and generate an answer grounded in them."""
    documents = vector_db.similarity_search(query=query, k=k)

    context = ""
    for doc in documents:
        context += doc.page_content + "\n\n"

    prompt = f"""You are a helpful assistant and provide answer based on the provided context.
Context: {context}

Question: {query}

Answer:"""

    llm = get_llm()
    answer = llm.invoke(prompt)
    return extract_text(answer.content)


# ---------- Session state ----------

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, text) tuples


# ---------- Document upload flow ----------

if not st.session_state.document_uploaded:
    file = st.file_uploader(label="Select Your PDF File", type="pdf")
    if file:
        save_path = "uploaded_document.pdf"
        with open(save_path, "wb") as f:
            f.write(file.getvalue())

        with st.spinner("Processing document... (loading, splitting, embedding)"):
            try:
                st.session_state.vector_db = document_processing(save_path)
                st.session_state.document_uploaded = True
                st.success("File uploaded and processed successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to process document: {e}")

# ---------- Chat flow (only after a document is processed) ----------

else:
    st.caption("Document loaded. Ask a question below.")

    # Show previous messages
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

    query = st.chat_input("Ask a question about your document...")

    if query:
        st.session_state.chat_history.append(("user", query))
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = answer_question(st.session_state.vector_db, query)
                except Exception as e:
                    response = f"Error while generating answer: {e}"
            st.markdown(response)

        st.session_state.chat_history.append(("assistant", response))

    # Optional: let the user upload a different document
    if st.button("Upload a different document"):
        st.session_state.document_uploaded = False
        st.session_state.vector_db = None
        st.session_state.chat_history = []
        st.rerun()