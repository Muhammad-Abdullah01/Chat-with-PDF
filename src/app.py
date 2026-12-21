from generate import answer

print("Ask about the story book. Type 'quit' to exit.")
while True:
    q = input("\nQuestion: ").strip()
    if q.lower() in {"quit", "exit", ""}:
        break
    res = answer(q)
    print("\nAnswer:", res["answer"])
    if not res["llm_called"]:
        print("(refused before calling the LLM: low retrieval score)")
    print("\nSources:")
    for i, h in enumerate(res["sources"], start=1):
        mark = "  <- cited" if i in res["cited"] else ""
        print(f"  [{i}] pages {h['page_start']}-{h['page_end']}  {h['chunk_id']}  score={h['score']}{mark}")

