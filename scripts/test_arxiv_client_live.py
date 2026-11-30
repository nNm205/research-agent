import json
from clients.arxiv_client import ArxivClient

def main():
    with ArxivClient() as client:
        # Test 1: Search
        print("\n===== SEARCH PAPERS =====")

        papers = client.search(
            query='all:"AI agents"',
            max_results=5
        )

        print(f"Found {len(papers)} papers.")

        for paper in papers:
            print(f"[{paper.id}] {paper.title}")

        if not papers:
            return

        # Test 2: Paper Details
        print("\n===== PAPER DETAILS =====")

        paper = client.get_paper(papers[0].id)
        print(paper.model_dump_json(indent=2))

        # Test 3: Identity
        print("\n===== PAPER IDENTITY =====")

        print("ID:", paper.id)
        print("Canonical ID:", paper.canonical_id)
        print("Version:", paper.version)
        print("Versioned ID:", paper.versioned_id)
        print("Source Key:", paper.source_key)

        # Test 4: Source Provenance
        print("\n===== SOURCE PROVENANCE =====")

        print("Source:", paper.source)
        print("URL:", paper.url)
        print("arXiv first submission:", paper.published)
        print("Retrieved version date:", paper.updated)
        print("Retrieved At:", paper.retrieved_at)

        # Test 5: JSON Serialization
        print("\n===== JSON SERIALIZATION =====")

        observation = {
            "success": True,
            "data": paper.model_dump(mode="json")
        }

        print(json.dumps(observation, ensure_ascii=False, indent=2))

        # Test 6: Pagination
        print("\n===== PAGINATION =====")

        page_two = client.search(
            query='all:"AI agents"',
            start=5,
            max_results=5
        )

        for item in page_two:
            print(f"[{item.id}] {item.title}")

        # Test 7: No Results
        print("\n===== NO RESULTS =====")

        empty = client.search(
            query='ti:"zzzxq987654321notaresearchpaper"',
            max_results=5
        )

        print(empty)

if __name__ == "__main__":
    main()
