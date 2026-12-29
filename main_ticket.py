# Interactive classification and search over tickets and KB articles.
import pandas as pd

from ticket_search.config import DATA_DIR, LLM_MODEL
from ticket_search.resolve import resolve
from ticket_search.hybrid_search import reciprocal_rank_fusion
from ticket_search.semantic_search import semantic_search
from ticket_search.keyword_search import keyword_search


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


# def ask_scope():
#     while True:
#         scope = input("Search in all/tickets/tickets2/kb/kb2 [all]: ").strip().lower()
#         if scope == "":
#             scope = "all"
#         if scope in SCOPES:
#             return scope
#         print("Choose one of: all, tickets, tickets2, kb, kb2.")


def ask_k():
    while True:
        k = input("Number of results [5]: ").strip()
        if k == "":
            k = "5"
        if k.isdigit() and int(k) > 0:
            return int(k)
        print("Enter a whole number above 0.")

if __name__ == "__main__":
    query = ask_query()
    k = ask_k()
    print("\nQuery:", query, "\n")

    results_semantic = semantic_search(query, k)
    results_keyword = keyword_search(query, k)

    print("SEMANTIC SEARCH:\n")
    for r in results_semantic:
        title = r["subject"]
        similarity = "%.3f" % r["similarity"]
        line = similarity + "  " + r["source"].ljust(7) + "  " + r["id"].ljust(6) + "  [" + r["queue"] + "]  " + title
        print(line)

    print("\nKEYWORD SEARCH:\n")
    for r in results_keyword:
        title = r["subject"]
        score = "%.3f" % r["score"]
        line = score + "  " + r["source"].ljust(7) + "  " + r["id"].ljust(6) + "  [" + r["queue"] + "]  " + title
        print(line)

    results = reciprocal_rank_fusion(
        results_semantic, results_keyword, limit=k
    )
    print("\nRECIPROCAL RANK FUSION:\n")
    for r in results:
        score = "%.4f" % r["rrf_score"]
        line = score + "  " + r["source"].ljust(7) + "  " + r["id"].ljust(6) + "  [" + r["queue"] + "]  " + r["subject"]
        print(line)

    print("\nResolution (" + LLM_MODEL + "):\n")
    resolve(query, results)
