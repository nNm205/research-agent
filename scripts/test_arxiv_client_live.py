import json
from clients.arxiv_client import ArxivClient

def main():
    with ArxivClient() as client:
        # Test 1: Search papers
        print("\n=================== SEARCH PAPERS ===================")

        papers = client.search(
            query='all:"AI agents"',
            max_results=5
        )

        print(f"Found {len(papers)} papers.")

        for paper in papers:
            print(f"- [{paper['id']}] {paper['title']}")

        if not papers:
            return

        # Test 2: Get paper details
        print("\n=================== PAPER DETAILS ===================")

        paper_id = papers[0]["id"]
        paper = client.get_paper(paper_id)

        print(json.dumps(paper, ensure_ascii=False, indent=2))

        # Test 3: Pagination
        print("\n=================== PAGINATION ===================")

        page_two = client.search(
            query='all:"AI agents"',
            start=5,
            max_results=5
        )

        for paper in page_two:
            print(f"- [{paper['id']}] {paper['title']}")

        # Test 4: No results
        print("\n=================== NO RESULTS ===================")

        empty_results = client.search(
            query='ti:"zzzxq987654321notaresearchpaper"',
            max_results=5
        )

        print(empty_results)

if __name__ == "__main__":
    main()
