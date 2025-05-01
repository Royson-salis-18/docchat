import streamlit as st
import os
from main import DocumentProcessor

# Configure page
st.set_page_config(page_title="DocChat - PDF Q&A System", layout="wide")

# App title and description
st.title("💬 DocChat - Interactive Document Q&A")
st.subheader("Ask questions about your PDF documents")

# Initialize document processor
@st.cache_resource
def get_processor():
    return DocumentProcessor(model_name="deepseek-r1:latest", 
                            llm_name="deepseek-r1:latest")

processor = get_processor()

# Sidebar configuration
with st.sidebar:
    st.header("Document Settings")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload your document",
        type="pdf",
        accept_multiple_files=False,
        help="Currently supporting PDF files only"
    )
    
    # Advanced settings (hidden by default)
    with st.expander("Advanced Settings", expanded=False):
        chunk_size = st.slider("Chunk Size", 500, 5000, 2000, 100, 
                              help="Size of document chunks for processing")
        chunk_overlap = st.slider("Chunk Overlap", 0, 500, 200, 10,
                                help="Amount of text overlap between chunks")
        retrieval_k = st.slider("Results to Retrieve", 1, 10, 4, 1,
                              help="Number of document chunks to use for answers")

# Initialize or reset chat
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "document_store" not in st.session_state:
    st.session_state.document_store = None

# Process uploaded document
if uploaded_file:
    with st.spinner("Processing document..."):
        # Save and process the uploaded file
        docs_dir = 'document_storage/'
        os.makedirs(docs_dir, exist_ok=True)
        file_path = os.path.join(docs_dir, uploaded_file.name)
        
        # Save file if not already saved
        if not os.path.exists(file_path):
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Create document store with custom settings
            st.session_state.document_store = processor.create_document_store(
                file_path=file_path,
                chunk_size=chunk_size if 'chunk_size' in locals() else 2000,
                chunk_overlap=chunk_overlap if 'chunk_overlap' in locals() else 200
            )
            
            st.success(f"Document processed: {uploaded_file.name}")
        else:
            if st.session_state.document_store is None:
                st.session_state.document_store = processor.create_document_store(
                    file_path=file_path,
                    chunk_size=chunk_size if 'chunk_size' in locals() else 2000,
                    chunk_overlap=chunk_overlap if 'chunk_overlap' in locals() else 200
                )

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input
if question := st.chat_input("Ask a question about your document"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": question})
    
    # Display user message
    with st.chat_message("user"):
        st.write(question)
    
    # Generate response if document is loaded
    if st.session_state.document_store:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Get relevant documents
                k_val = retrieval_k if 'retrieval_k' in locals() else 4
                relevant_docs = processor.retrieve_relevant_content(
                    st.session_state.document_store, 
                    question, 
                    k=k_val
                )
                
                # Generate answer
                response = processor.answer_question(question, relevant_docs)
                
                # Display response
                st.write(response)
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
    else:
        with st.chat_message("assistant"):
            st.write("Please upload a document first to enable questions.")
            st.session_state.messages.append({"role": "assistant", "content": "Please upload a document first to enable questions."})

# Footer
st.divider()
st.caption("DocChat uses local LLMs to ensure your documents remain private.")