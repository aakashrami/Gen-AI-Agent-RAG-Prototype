import os
import argparse
from dotenv import load_dotenv
from pathlib import Path

from langchain_google_genai import GoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- CONFIGURATION ---
CHROMA_DB_PATH = "chroma_db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gemini-pro"

def main():
    """Main function to run the Q&A chain."""
    # --- LOAD ENVIRONMENT VARIABLES ---
    # Build a path to the .env file from the current script's location
    env_path = Path(__file__).parent.parent.parent / '.env'
    load_dotenv(dotenv_path=env_path) # <-- Explicitly provide the path
    # Load Google API Key from .env file
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY not found. Please create a .env file.")
        return
    #else:
    #    print("found")

    # --- PARSE COMMAND-LINE ARGUMENTS ---
    parser = argparse.ArgumentParser(description="Ask a question to the QMS Copilot.")
    parser.add_argument("question", type=str, help="The question to ask the documents.")
    args = parser.parse_args()
    user_question = args.question

    # --- LOAD EMBEDDING MODEL ---
    print("Loading embedding model...")
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # --- LOAD EXISTING VECTOR DATABASE ---
    print(f"Loading vector database from: {CHROMA_DB_PATH}")
    vector_db = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embedding_model)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3}) # Retrieve top 3 chunks

    # --- DEFINE PROMPT TEMPLATE ---
    prompt_template_str = """
    You are an expert Reliability Engineering assistant.
    Using ONLY the context provided below, answer the user's question concisely and accurately.
    If the answer is not in the context, state that you do not have enough information to answer.
    Cite the source document for every claim you make.

    [CONTEXT]
    {context}
    [/CONTEXT]

    USER'S QUESTION: {question}
    """
    prompt_template = PromptTemplate.from_template(prompt_template_str)

    # --- INITIALIZE THE LLM ---
    llm = GoogleGenerativeAI(model=LLM_MODEL_NAME)

    # --- BUILD THE RAG CHAIN ---
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )

    # --- ASK THE QUESTION ---
    print("\nAsking question...")
    print(f"-> {user_question}")
    answer = rag_chain.invoke(user_question)
    print("\n[CO-PILOT ANSWER]")
    print(answer)
    print("\n" + "="*50)


if __name__ == "__main__":
    main()
