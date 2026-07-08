import arxiv
import os
import csv
import time
import requests

OUTPUT_DIR = "papers"
os.makedirs(OUTPUT_DIR, exist_ok=True)

search = arxiv.Search(
    query="artificial intelligence agent multi-agent reinforcement learning",
    max_results=20,
    sort_by=arxiv.SortCriterion.Relevance,
)

client = arxiv.Client()
papers = []
downloaded = 0

for result in client.results(search):
    paper_id = result.entry_id.split("/")[-1]
    pdf_filename = paper_id + ".pdf"
    pdf_path = os.path.join(OUTPUT_DIR, pdf_filename)

    if os.path.exists(pdf_path):
        print("[SKIP]", result.title)
        papers.append({"title": result.title, "authors": ", ".join([a.name for a in result.authors]), "summary": result.summary[:200]})
        continue

    try:
        pdf_url = result.pdf_url
        print("[DOWNLOADING]", result.title[:60])
        resp = requests.get(pdf_url, timeout=30)
        if resp.status_code == 200:
            with open(pdf_path, "wb") as f:
                f.write(resp.content)
            downloaded += 1
            print("[OK] Downloaded:", downloaded)
        else:
            print("[FAIL] HTTP", resp.status_code)
    except Exception as e:
        print("[ERROR]", e)

    time.sleep(2)
    if downloaded >= 20:
        break

print()
print("Total downloaded:", downloaded)
