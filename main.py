import os
import logging
from typing import List, Dict, Any, Optional, Union

# Configure logging
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import required libraries
try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain.vectorstores import FAISS
    from langchain_ollama import OllamaEmbeddings
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama.llms import OllamaLLM
except ImportError as e:
    logger.error(f"Required package missing: {e}")
    raise

class DocumentProcessor:
    """
    A class for processing PDF documents, creating vector stores, 
    and answering questions using local language models.
    """
    
    def __init__(
        self, 
        model_name: str = "deepseek-embedding:latest",
        llm_name: str = "deepseek-r1:latest",
        storage_dir: str = "document_storage"
    ):
        """
        Initialize the document processor with models and storage location.
        
        Args:
            model_name: The name of the embedding model to use
            llm_name: The name of the LLM to use for answering questions
            storage_dir: Directory to store processed documents
        """
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        
        # Initialize models
        try:
            self.embeddings = OllamaEmbeddings(model=model_name)
            self.llm = OllamaLLM(model=llm_name)
            logger.info(f"Successfully initialized models: {model_name}, {llm_name}")
        except Exception as e:
            logger.error(f"Failed to initialize models: {e}")
            raise
            
        # Create prompt for answering questions
        self.qa_template = """
        You are a helpful document assistant tasked with answering questions based on specific content.
        
        DOCUMENT SECTIONS:
        {context}
        
        USER QUESTION:
        {question}
        
        INSTRUCTIONS:
        1. Base your answer ONLY on the document sections provided above
        2. If the information isn't in the provided sections, admit you don't know
        3. Keep your answer clear and concise (maximum 3 sentences)
        4. Do not reference the document or yourself in your answer
        
        YOUR ANSWER:
        """
        
    def process_document(self, file_path: str) -> List:
        """
        Extract and process text from a PDF document.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of document chunks
        """
        try:
            # Validate file exists and is PDF
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Document not found: {file_path}")
                
            if not file_path.lower().endswith('.pdf'):
                raise ValueError("Only PDF documents are currently supported")
            
            # Load document
            document_loader = PyPDFLoader(file_path)
            documents = document_loader.load()
            logger.info(f"Loaded document: {file_path}, {len(documents)} pages")
            
            return documents
            
        except Exception as e:
            logger.error(f"Error processing document: {e}")
            raise
    
    def chunk_document(
        self, 
        documents: List, 
        chunk_size: int = 2000, 
        chunk_overlap: int = 200
    ) -> List:
        """
        Split documents into overlapping chunks for better retrieval.
        
        Args:
            documents: List of document objects
            chunk_size: Maximum size of each chunk
            chunk_overlap: Amount of overlap between chunks
            
        Returns:
            List of document chunks
        """
        try:
            # Create text splitter with custom parameters
            document_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                add_start_index=True,
                separators=["\n\n", "\n", " ", ""]
            )
            
            # Split documents into chunks
            chunked_documents = document_splitter.split_documents(documents)
            logger.info(f"Created {len(chunked_documents)} document chunks")
            
            return chunked_documents
            
        except Exception as e:
            logger.error(f"Error chunking document: {e}")
            raise
    
    def create_document_store(
        self, 
        file_path: str,
        chunk_size: int = 2000,
        chunk_overlap: int = 200
    ) -> Any:
        """
        Process a document and create a searchable vector store.
        
        Args:
            file_path: Path to the PDF file
            chunk_size: Maximum size of each chunk
            chunk_overlap: Amount of overlap between chunks
            
        Returns:
            Vector store object
        """
        try:
            # Process document
            documents = self.process_document(file_path)
            
            # Split into chunks
            chunked_documents = self.chunk_document(
                documents, 
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            
            if not chunked_documents:
                logger.warning("No text chunks were created from the document")
                return None
            
            # Create vector store
            vector_store = FAISS.from_documents(chunked_documents, self.embeddings)
            logger.info(f"Created vector store with {len(chunked_documents)} chunks")
            
            return vector_store
            
        except Exception as e:
            logger.error(f"Error creating vector store: {e}")
            raise
    
    def retrieve_relevant_content(
        self, 
        vector_store: Any, 
        query: str, 
        k: int = 4
    ) -> List:
        """
        Retrieve the most relevant document chunks for a query.
        
        Args:
            vector_store: Vector store containing document embeddings
            query: Question or query string
            k: Number of relevant chunks to retrieve
            
        Returns:
            List of relevant document chunks
        """
        try:
            if not vector_store:
                logger.error("Vector store is not initialized")
                return []
            
            # Perform semantic search
            relevant_chunks = vector_store.similarity_search(query, k=k)
            logger.info(f"Retrieved {len(relevant_chunks)} relevant chunks")
            
            return relevant_chunks
            
        except Exception as e:
            logger.error(f"Error retrieving relevant content: {e}")
            return []
    
    def answer_question(self, question: str, relevant_chunks: List) -> str:
        """
        Generate an answer to a question based on relevant document chunks.
        
        Args:
            question: User question
            relevant_chunks: List of relevant document chunks
            
        Returns:
            Generated answer
        """
        try:
            if not relevant_chunks:
                return "I don't have enough information to answer that question based on the document."
            
            # Combine relevant chunks into context
            context = "\n\n".join([chunk.page_content for chunk in relevant_chunks])
            
            # Create prompt
            prompt = ChatPromptTemplate.from_template(self.qa_template)
            
            # Create and execute chain
            chain = prompt | self.llm
            
            # Generate answer
            response = chain.invoke({"question": question, "context": context})
            logger.info(f"Generated answer for question: {question[:50]}...")
            
            return response
            
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            return f"I encountered an error while processing your question. Please try again."

if __name__ == "__main__":
    # Simple test
    processor = DocumentProcessor()
    print("Document processor initialized successfully")