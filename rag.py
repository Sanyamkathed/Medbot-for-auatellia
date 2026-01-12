"""
Medical RAG System using Ollama and Llama2
This system extracts information from medical PDFs and answers questions about diseases and treatments.
"""

import os
import sys
from typing import List, Tuple
import warnings

warnings.filterwarnings('ignore')


# Check and install required packages
def check_and_install_packages():
    """Check if required packages are installed, if not install them"""
    required_packages = {
        'PyPDF2': 'PyPDF2',
        'langchain': 'langchain',
        'langchain_community': 'langchain-community',
        'sentence_transformers': 'sentence-transformers',
        'chromadb': 'chromadb',
        'ollama': 'ollama'
    }

    missing_packages = []
    for package, pip_name in required_packages.items():
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(pip_name)

    if missing_packages:
        print(f"Installing missing packages: {', '.join(missing_packages)}")
        import subprocess
        for package in missing_packages:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print("All packages installed successfully!\n")


# Install packages if needed
check_and_install_packages()

# Now import the packages
import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import ollama


class MedicalRAGSystem:
    def __init__(self, pdf_path: str, collection_name: str = "medical_kb"):
        """
        Initialize the RAG system

        Args:
            pdf_path: Path to the medical PDF file
            collection_name: Name for the vector database collection
        """
        self.pdf_path = pdf_path
        self.collection_name = collection_name
        self.vectorstore = None
        self.embeddings = None

        print("Initializing Medical RAG System...")
        self._validate_pdf()
        self._setup_embeddings()
        self._load_and_process_pdf()
        print("System ready!\n")

    def _validate_pdf(self):
        """Validate that the PDF file exists"""
        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(f"PDF file not found at: {self.pdf_path}")
        if not self.pdf_path.lower().endswith('.pdf'):
            raise ValueError("File must be a PDF")

    def _setup_embeddings(self):
        """Setup the embedding model"""
        try:
            print("Loading embedding model (this may take a moment)...")
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}
            )
            print("Embedding model loaded successfully!")
        except Exception as e:
            raise Exception(f"Error loading embedding model: {str(e)}")

    def _extract_text_from_pdf(self) -> str:
        """Extract text content from PDF"""
        try:
            print(f"Extracting text from PDF: {self.pdf_path}")
            text = ""
            with open(self.pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                total_pages = len(pdf_reader.pages)
                print(f"Processing {total_pages} pages...")

                for page_num, page in enumerate(pdf_reader.pages, 1):
                    text += page.extract_text()
                    if page_num % 10 == 0:
                        print(f"Processed {page_num}/{total_pages} pages...")

            print(f"Extracted {len(text)} characters from PDF")
            return text
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")

    def _load_and_process_pdf(self):
        """Load PDF and create vector database"""
        try:
            # Extract text
            text = self._extract_text_from_pdf()

            if not text.strip():
                raise ValueError("No text could be extracted from the PDF")

            # Split text into chunks
            print("Splitting text into chunks...")
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )

            chunks = text_splitter.split_text(text)
            print(f"Created {len(chunks)} text chunks")

            # Create documents
            documents = [Document(page_content=chunk) for chunk in chunks]

            # Create vector database
            print("Creating vector database (this may take a moment)...")
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                collection_name=self.collection_name
            )
            print("Vector database created successfully!")

        except Exception as e:
            raise Exception(f"Error processing PDF: {str(e)}")

    def _retrieve_relevant_context(self, query: str, k: int = 4) -> List[str]:
        """Retrieve relevant context from vector database"""
        try:
            docs = self.vectorstore.similarity_search(query, k=k)
            contexts = [doc.page_content for doc in docs]
            return contexts
        except Exception as e:
            print(f"Error retrieving context: {str(e)}")
            return []

    def _generate_response(self, query: str, context: str) -> str:
        """Generate response using Ollama"""
        try:
            prompt = f"""You are a medical assistant. Use the following context from a medical reference book to answer the question. If the answer is not in the context, say so clearly.

Context:
{context}

Question: {query}

Answer: Provide a clear, accurate answer based on the context above. Include relevant symptoms and treatments if applicable."""

            response = ollama.generate(
                model='llama2',
                prompt=prompt
            )

            return response['response']
        except Exception as e:
            return f"Error generating response: {str(e)}\nPlease ensure Ollama is running with 'ollama serve' command."

    def query(self, question: str, verbose: bool = False) -> str:
        """
        Query the RAG system

        Args:
            question: The question to ask
            verbose: Whether to print retrieval information

        Returns:
            The generated answer
        """
        try:
            print(f"\nQuestion: {question}")
            print("-" * 80)

            # Retrieve relevant context
            print("Retrieving relevant information...")
            contexts = self._retrieve_relevant_context(question)

            if not contexts:
                return "Could not retrieve relevant information from the database."

            combined_context = "\n\n".join(contexts)

            if verbose:
                print(f"\nRetrieved {len(contexts)} relevant chunks:")
                for i, ctx in enumerate(contexts, 1):
                    print(f"\nChunk {i}:")
                    print(ctx[:200] + "..." if len(ctx) > 200 else ctx)
                print("\n" + "-" * 80)

            # Generate response
            print("Generating answer...")
            answer = self._generate_response(question, combined_context)

            print("\nAnswer:")
            print(answer)
            print("-" * 80)

            return answer

        except Exception as e:
            error_msg = f"Error processing query: {str(e)}"
            print(error_msg)
            return error_msg


def main():
    """Main function to run the RAG system"""

    # ========== CONFIGURE YOUR PDF PATH HERE ==========
    PDF_PATH = "standard-treatment-guidelines.pdf"  # <-- CHANGE THIS TO YOUR PDF PATH
    # ==================================================

    try:
        # Initialize the RAG system
        rag_system = MedicalRAGSystem(pdf_path=PDF_PATH)

        print("\n" + "=" * 80)
        print("Medical RAG System - Ready to Answer Questions")
        print("=" * 80)
        print("\nYou can ask questions about diseases, symptoms, and treatments.")
        print("Type 'exit' or 'quit' to stop.\n")

        # Interactive query loop
        while True:
            user_input = input("\nYour question: ").strip()

            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\nThank you for using the Medical RAG System!")
                break

            if not user_input:
                print("Please enter a valid question.")
                continue

            # Query the system
            rag_system.query(user_input, verbose=False)

    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\n⚠️  Please update the PDF_PATH variable in the code with your actual PDF file path.")
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        print("\n⚠️  Make sure:")
        print("   1. Ollama is installed and running ('ollama serve')")
        print("   2. Llama2 model is downloaded ('ollama pull llama2')")
        print("   3. Your PDF path is correct")


if __name__ == "__main__":
    main()