# Gen AI Agent - Reliability Engineering - RAG Prototype

This project is a functional prototype of a **"Gen AI Agent for Reliability Engineering"**, an AI-powered chatbot designed to answer technical questions based on a private knowledge base of engineering documents. It demonstrates a complete, end-to-end **Retrieval-Augmented Generation (RAG)** pipeline, a core pattern in modern Generative AI development. This system allows a reliability engineer to ask complex questions in natural language (e.g., "What were the primary failure modes for the new SSD component in the last stress test?") and receive accurate, synthesized answers grounded in specific technical documents.

***

## 🚀 Key Features & Concepts Demonstrated

* **End-to-End RAG Pipeline**: Implements the full RAG workflow: loading documents, splitting them into chunks, generating vector embeddings, indexing them, retrieving relevant context, and generating a final answer.
* **Modern AI Stack**: Utilizes industry-standard open-source libraries:
    * **LangChain**: For orchestrating the entire RAG chain.
    * **ChromaDB**: As a lightweight, local vector database for storing and searching embeddings.
    * **SentenceTransformers (Hugging Face)**: For generating high-quality text embeddings locally.
    * **Google Gemini**: As the core Large Language Model (LLM) for reasoning and answer generation.
* **Systematic Prompt Engineering**: A carefully crafted prompt template instructs the LLM to answer questions based *only* on the provided context, significantly reducing hallucinations and improving factual accuracy.
* **Modern Python Project Structure**: Organized as an installable Python package with dependencies managed by `pyproject.toml`.

***

## 🏛️ Architecture

The application follows a standard RAG architecture.

### Data Loading & Processing (Ingestion)
1.  PDF documents from the `data/` directory are loaded, parsed, and split into smaller, manageable text chunks.
2.  Each text chunk is converted into a numerical vector (an embedding) using a SentenceTransformer model.
3.  These embeddings are stored in a local ChromaDB vector store. This is a one-time process.

### Live Inference (Q&A)
1.  A user asks a question.
2.  The question is embedded using the same model.
3.  ChromaDB performs a similarity search to find the most relevant document chunks.
4.  The retrieved chunks and the original question are inserted into a prompt template.
5.  This final, augmented prompt is sent to the Gemini API to generate a grounded answer.

***

## 🛠️ Setup & How to Run

### Prerequisites
* Python 3.9+
* A Google AI Studio API Key (for Gemini). You can get one for free [here](https://aistudio.google.com/app/apikey).

### Installation
1.  **Clone the repository**:
    ```sh
    git clone [https://github.com/your-username/GenAI_Agent_RAG_Prototype.git](https://github.com/your-username/GenAI_Agent_RAG_Prototype.git)
    cd GenAI_Agent_RAG_Prototype
    ```
2.  **Create and activate a virtual environment**:
    ```sh
    python -m venv .venv
    source .venv/bin/activate
    ```
3.  **Install the project dependencies**:
    ```sh
    pip install -e .
    ```

### Running the Application
1.  **Set your API key**: Create a `.env` file in the root of the project and add your key:
    ```
    GOOGLE_API_KEY="your_api_key_here"
    ```
2.  **Ingest the data**: Run the ingestion script once to process the sample documents and build the vector database. This will create a `chroma_db` directory containing the indexed data.
    ```sh
    python -m GenAI_Agent.ingest
    ```
3.  **Ask a question!** Run the main application to start asking questions.
    ```sh
    # Example question
    python -m GenAI_Agent.main "What were the main findings of the NVMe SSD failure analysis?"

    # Ask your own question
    python -m GenAI_Agent.main "What is the recommended thermal threshold for the Titan GPU?"
    ```