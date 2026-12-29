from ticket_search.config import LLM_MODEL
from kb_search.hybrid_search import reciprocal_rank_fusion, validate_index
from kb_search.keyword_search import keyword_search
from kb_search.resolve import resolve
from kb_search.semantic_search import semantic_search
from config import DATA_DIR
import pandas as pd

def ask_query():
    test = pd.read_parquet(DATA_DIR / "test.parquet").set_index("id")
    examples = [str(i) for i in test.index[:5]]
    print(len(test), "test tickets, for example ids: " + ", ".join(examples))
    while True:
        text = input("Query (any text, or a test ticket id): ").strip()
        if text == "":
            continue
        if not text.isdigit():
            return text
        if int(text) in test.index:
            return test.loc[int(text), "full_text"]
        print("No test ticket with id " + text + ".")


def ask_k():
    while True:
        value = input("Number of results [5]: ").strip()
        if value == "":
            return 5
        if value.isdigit() and int(value) > 0:
            return int(value)
        print("Enter a whole number above 0.")


def source_text(document):
    metadata = document.metadata
    text = metadata["title"] + "  [" + metadata["source_path"] + "]"
    heading = metadata.get("heading")
    if heading:
        text += "  (" + heading + ")"
    return text


def print_results(title, results, limit):
    print(title + ":\n")
    for index, document in enumerate(results[:limit], start=1):
        print(str(index) + ". " + source_text(document))


if __name__ == "__main__":
    query = ask_query()
    k = ask_k()
    print("\nQuery:", query, "\n")

    validate_index()
    candidate_k = max(k, 20)
    results_semantic = semantic_search(query, candidate_k)
    results_keyword = keyword_search(query, candidate_k)

    print_results("SEMANTIC SEARCH", results_semantic, k)
    print_results("\nKEYWORD SEARCH", results_keyword, k)

    results = reciprocal_rank_fusion(
        results_semantic,
        results_keyword,
        limit=k,
    )
    print("\nRECIPROCAL RANK FUSION:\n")
    for document in results:
        score = "%.4f" % document.metadata["rrf_score"]
        print(score + "  " + source_text(document))

    print("\nResolution (" + LLM_MODEL + "):\n")
    resolve(query, results)
