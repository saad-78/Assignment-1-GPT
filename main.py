from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA


def build_vector_store(speech_path: str) -> Chroma:
    """
    1. Load the speech from a text file.
    2. Split it into smaller chunks.
    3. Create embeddings for each chunk.
    4. Store everything in a Chroma vector store.
    """
    loader = TextLoader(speech_path, encoding="utf-8")
    documents = loader.load()

    text_splitter = CharacterTextSplitter(
        chunk_size=500,      
        chunk_overlap=50,    
        separator="\n"       
    )
    chunks = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="ambedkar_speech"
    )

    return vector_store


def build_qa_chain(vector_store: Chroma) -> RetrievalQA:
    """
    Create a RetrievalQA chain that:
    - Uses Chroma as retriever.
    - Uses Ollama with the Mistral model as the LLM.
    """
    llm = Ollama(
        model="mistral",  
        temperature=0.1    
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False 
    )

    return qa_chain


def main():
    """
    Command-line loop:
    - Build the vector store once at startup.
    - Build the RetrievalQA chain.
    - Repeatedly ask the user for questions until they type 'exit' or 'quit'.
    """
    speech_path = "speech.txt"

    print("Loading and indexing speech. This runs once at startup...")
    vector_store = build_vector_store(speech_path)
    qa_chain = build_qa_chain(vector_store)

    print("\nAmbedkarGPT - Q&A over the provided speech excerpt.")
    print("Type your question and press Enter.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_query = input("Your question: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not user_query:
            print("Please enter a non-empty question.")
            continue

        result = qa_chain({"query": user_query})

        answer = result.get("result", "").strip()
        print(f"\nAnswer:\n{answer}\n")


if __name__ == "__main__":
    main()
