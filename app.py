import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama
import openai
import time

from dotenv import load_dotenv
load_dotenv()

## Load API Keys
os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY")
os.environ['GROQ_API_KEY'] = os.getenv("GROQ_API_KEY")
os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Combined Q&A and RAG Chatbot"

groq_api_key = os.getenv("GROQ_API_KEY")

# Import HuggingFace Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Initialize Groq LLM for RAG
llm_groq = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant")

# RAG Prompt Template
rag_prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question
    <context>
    {context}
    </context>
    Question:{input}
    """
)

# Chatbot Prompt Template
chatbot_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries"),
        ("user", "Question:{question}")
    ]
)

def create_vector_embedding():
    """Create vector embeddings from PDF documents"""
    if "vectors" not in st.session_state:
        st.session_state.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        st.session_state.loader = PyPDFDirectoryLoader("research_papers")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(
            st.session_state.docs[:50]
        )
        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents, 
            st.session_state.embeddings
        )

def generate_chatbot_response(question, llm_model, temperature, max_tokens):
    """Generate response from chatbot"""
    llm = Ollama(model=llm_model)
    output_parser = StrOutputParser()
    chain = chatbot_prompt | llm | output_parser
    answer = chain.invoke({'question': question})
    return answer

# Main App Configuration
st.set_page_config(page_title="AI Assistant Hub", page_icon="🤖", layout="wide")

# Sidebar Configuration
st.sidebar.title("⚙️ Configuration")
app_mode = st.sidebar.radio(
    "Select Mode:",
    ["📄 RAG Document Q&A", "💬 General Chatbot"]
)

# Main Title
st.title("🤖 AI Assistant Hub")
st.markdown("---")

# RAG Document Q&A Mode
if app_mode == "📄 RAG Document Q&A":
    st.header("📄 RAG Document Q&A with Groq and Llama3")
    st.write("Ask questions based on your research papers")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_prompt = st.text_input("Enter your query from the research paper:", key="rag_input")
    
    with col2:
        st.write("")
        st.write("")
        if st.button("📚 Create Embeddings", use_container_width=True):
            with st.spinner("Creating vector database..."):
                try:
                    create_vector_embedding()
                    st.success("✅ Vector Database is ready!")
                except Exception as e:
                    st.error(f"Error creating embeddings: {str(e)}")
    
    if user_prompt:
        if "vectors" not in st.session_state:
            st.warning("⚠️ Please create document embeddings first!")
        else:
            with st.spinner("Searching for answer..."):
                try:
                    document_chain = create_stuff_documents_chain(llm_groq, rag_prompt)
                    retriever = st.session_state.vectors.as_retriever()
                    retrieval_chain = create_retrieval_chain(retriever, document_chain)
                    
                    start = time.process_time()
                    response = retrieval_chain.invoke({'input': user_prompt})
                    response_time = time.process_time() - start
                    
                    st.success("**Answer:**")
                    st.write(response['answer'])
                    st.info(f"⏱️ Response time: {response_time:.2f} seconds")
                    
                    # Document similarity search expander
                    with st.expander("📑 View Similar Document Chunks"):
                        for i, doc in enumerate(response['context']):
                            st.markdown(f"**Chunk {i+1}:**")
                            st.write(doc.page_content)
                            st.markdown('---')
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

# General Chatbot Mode
elif app_mode == "💬 General Chatbot":
    st.header("💬 General Q&A Chatbot with Ollama")
    st.write("Ask me anything!")
    
    # Sidebar settings for chatbot
    st.sidebar.subheader("Chatbot Settings")
    llm_model = st.sidebar.selectbox(
        "Select Model:",
        ["llama3", "gemma:2b", "gemma2:2b", "gemma3:1b"]
    )
    temperature = st.sidebar.slider(
        "Temperature:", 
        min_value=0.0, 
        max_value=1.0, 
        value=0.7,
        help="Higher values make output more random"
    )
    max_tokens = st.sidebar.slider(
        "Max Tokens:", 
        min_value=50, 
        max_value=300, 
        value=150,
        help="Maximum length of response"
    )
    
    # Chat interface
    user_input = st.text_input("You:", key="chatbot_input")
    
    if st.button("Send", use_container_width=True) or user_input:
        if user_input:
            with st.spinner("Thinking..."):
                try:
                    response = generate_chatbot_response(
                        user_input, 
                        llm_model, 
                        temperature, 
                        max_tokens
                    )
                    st.success("**Assistant:**")
                    st.write(response)
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")
        else:
            st.warning("⚠️ Please enter a question")
