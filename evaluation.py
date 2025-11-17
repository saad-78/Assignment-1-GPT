import json
import os
import glob
from typing import List, Dict, Any

from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA

from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics.pairwise import cosine_similarity



def load_corpus(corpus_dir: str):
    """Load all .txt files from corpus/ as LangChain Documents."""
    docs = []
    for path in glob.glob(os.path.join(corpus_dir, "*.txt")):
        loader = TextLoader(path, encoding="utf-8")
        file_docs = loader.load()
        for d in file_docs:
            d.metadata["source"] = os.path.basename(path)
        docs.extend(file_docs)
    return docs


def load_test_dataset(path: str):
    """Load test_dataset.json and return the list of questions."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["test_questions"]



def build_vector_store(documents, chunk_size: int, chunk_overlap: int, collection_name: str):
    """Split docs, embed with HF, store in Chroma."""
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n",
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
    )
    return vectordb, embeddings


def build_qa_chain(vectordb: Chroma):
    """Create Ollama Mistral + retriever + RetrievalQA chain."""
    llm = Ollama(
        model="mistral",
        temperature=0.1,
    )
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,  
    )
    return qa_chain, retriever



def compute_retrieval_metrics(retrieved_docs, expected_sources, k: int):
    """Hit@K, reciprocal rank, precision@K for a single question."""
    expected_sources = set(expected_sources)
    hits = 0
    rank = 0

    for idx, doc in enumerate(retrieved_docs[:k], start=1):
        src = doc.metadata.get("source")
        if src in expected_sources:
            hits += 1
            if rank == 0:
                rank = idx

    hit_at_k = 1 if hits > 0 else 0
    rr = 1.0 / rank if rank > 0 else 0.0
    precision_at_k = hits / float(k)
    return hit_at_k, rr, precision_at_k


def compute_text_metrics(pred: str, ref: str, embeddings_model):
    """ROUGE-L, BLEU, cosine similarity between answers."""
    pred = pred.strip()
    ref = ref.strip()

    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = rouge.score(ref, pred)
    rouge_l = rouge_scores["rougeL"].fmeasure

    smoothie = SmoothingFunction().method4
    bleu = sentence_bleu(
        [ref.split()],
        pred.split(),
        smoothing_function=smoothie,
    )

    emb_ref = embeddings_model.embed_query(ref)
    emb_pred = embeddings_model.embed_query(pred)
    cos = cosine_similarity([emb_ref], [emb_pred])[0][0]

    relevance = cos          
    faithfulness = rouge_l   

    return {
        "rougeL": rouge_l,
        "bleu": bleu,
        "cosine_similarity": float(cos),
        "relevance": float(relevance),
        "faithfulness": float(faithfulness),
    }



def evaluate_question(qa_chain, retriever, embeddings_model, q: Dict[str, Any]):
    question = q["question"]
    ground_truth = q["ground_truth"]
    expected_sources = q["source_documents"]

    retrieved_docs = retriever.get_relevant_documents(question)

    qa_output = qa_chain({"query": question})
    answer = qa_output["result"]

    hit, rr, p_at_k = compute_retrieval_metrics(retrieved_docs, expected_sources, k=5)
    text_metrics = compute_text_metrics(answer, ground_truth, embeddings_model)

    result = {
        "id": q["id"],
        "question": question,
        "ground_truth": ground_truth,
        "generated_answer": answer,
        "hit@5": hit,
        "rr@5": rr,
        "precision@5": p_at_k,
    }
    result.update(text_metrics)
    return result



def evaluate_strategy(name: str, docs, questions):
    """Run evaluation for a single chunking strategy."""
    if name == "small":
        chunk_size, chunk_overlap = 250, 50
    elif name == "medium":
        chunk_size, chunk_overlap = 550, 80
    elif name == "large":
        chunk_size, chunk_overlap = 900, 100
    else:
        raise ValueError(f"Unknown strategy {name}")

    vectordb, embeddings_model = build_vector_store(
        docs, chunk_size, chunk_overlap, collection_name=f"ambedkar_{name}"
    )
    qa_chain, retriever = build_qa_chain(vectordb)

    per_q_results = []
    for q in questions:
        res = evaluate_question(qa_chain, retriever, embeddings_model, q)
        per_q_results.append(res)

    # aggregate
    def avg(key):
        vals = [r[key] for r in per_q_results]
        return sum(vals) / len(vals)

    global_metrics = {
        "hit_rate@5": avg("hit@5"),
        "mrr@5": avg("rr@5"),
        "precision@5": avg("precision@5"),
        "avg_rougeL": avg("rougeL"),
        "avg_bleu": avg("bleu"),
        "avg_cosine_similarity": avg("cosine_similarity"),
        "avg_relevance": avg("relevance"),
        "avg_faithfulness": avg("faithfulness"),
    }

    return {
        "global_metrics": global_metrics,
        "per_question": per_q_results,
    }


def main():
    corpus_dir = "corpus"
    dataset_path = "test_dataset.json"

    print("Loading corpus and test dataset...")
    docs = load_corpus(corpus_dir)
    questions = load_test_dataset(dataset_path)

    strategies = ["small", "medium", "large"]
    all_results = {}

    for name in strategies:
        print(f"\nEvaluating strategy: {name}")
        all_results[name] = evaluate_strategy(name, docs, questions)

    # write JSON
    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\nEvaluation complete. Results written to test_results.json")


if __name__ == "__main__":
    main()
