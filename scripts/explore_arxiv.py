import json
import xml.etree.ElementTree as ET
import requests

BASE_URL = "https://export.arxiv.org/api/query"

NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/"
}

def normalize_text(text: str) -> str:
    return " ".join(text.split())

def parse_papers(xml_content: bytes) -> list[dict]:
    root = ET.fromstring(xml_content)
    papers = []

    for entry in root.findall("atom:entry", NAMESPACES):
        entry_id = entry.findtext("atom:id", default="", namespaces=NAMESPACES).strip()
        title = entry.findtext("atom:title", default="", namespaces=NAMESPACES)
        abstract = entry.findtext("atom:summary", default="", namespaces=NAMESPACES)

        # arXiv may return an error entry in an Atom feed.
        if "/api/errors" in entry_id:
            raise ValueError(f"arXiv API error: {abstract}")

        if "/abs/" not in entry_id or not title.strip():
            raise ValueError("Invalid paper metadata")

        authors = [
            normalize_text(author.text or "")
            for author in entry.findall("atom:author/atom:name", namespaces=NAMESPACES)
        ]
        published = entry.findtext("atom:published", default="", namespaces=NAMESPACES)
        updated = entry.findtext("atom:updated", default="", namespaces=NAMESPACES)
        categories = [
            category.attrib["term"]
            for category in entry.findall("atom:category", namespaces=NAMESPACES)
            if "term" in category.attrib
        ]
        pdf_url = next(
            (
                link.get("href")
                for link in entry.findall("atom:link", namespaces=NAMESPACES)
                if link.get("title") == "pdf"
            ),
            None
        )
        doi = entry.findtext("arxiv:doi", default=None, namespaces=NAMESPACES)
        paper_id = entry_id.split("/abs/", 1)[1]

        paper = {
            "id": paper_id,
            "source": "arxiv",
            "title": normalize_text(title),
            "authors": authors,
            "abstract": normalize_text(abstract),
            "published": published,
            "updated": updated,
            "categories": categories,
            "url": entry_id,
            "pdf_url": pdf_url,
            "doi": doi
        }

        papers.append(paper)

    return papers

def fetch_paper_by_id(paper_id: str) -> list[dict]:
    response = requests.get(
        BASE_URL,
        params={
            "id_list": paper_id,
            "max_results": 1
        },
        timeout=30
    )

    response.raise_for_status()
    return parse_papers(response.content)

def main():
    params = {
        "search_query": 'all:"AI agents"',
        "start": 0,
        "max_results": 5,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=30
    )

    print("Status Code:", response.status_code)

    response.raise_for_status()

    papers = parse_papers(response.content)
    print(f"\nRetrieved {len(papers)} papers.\n")
    # print(json.dumps(papers, ensure_ascii=False, indent=2))

    if not papers:
        print("No papers found.")
        return

    paper_id = papers[0]["id"]
    print("\nSelected Paper ID:", paper_id)

    # Respect arXiv API rate limits.
    import time

    time.sleep(3)

    details = fetch_paper_by_id(paper_id)

    print("\nPaper Details:")
    print(json.dumps(details, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()