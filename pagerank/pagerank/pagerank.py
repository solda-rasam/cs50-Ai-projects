import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000

def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    crawl_result = crawl(sys.argv[1])
    ranks = sample_pagerank(crawl_result, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(crawl_result, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")

def crawl(directory):
    pages = dict()
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?\s+)?href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename] if link in pages
        )
    return pages

def transition_model(corpus, page, damping_factor):
    distribution = {}
    num_pages = len(corpus)
    links = corpus[page]
    if not links:
        prob = 1 / num_pages
        for p in corpus:
            distribution[p] = prob
        return distribution
    base_prob = (1 - damping_factor) / num_pages
    for p in corpus:
        distribution[p] = base_prob
    link_prob = damping_factor / len(links)
    for link in links:
        distribution[link] += link_prob
    return distribution

def sample_pagerank(corpus, damping_factor, n):
    page_counts = {page: 0 for page in corpus}
    current_page = random.choice(list(corpus.keys()))
    page_counts[current_page] += 1
    for _ in range(n - 1):
        model = transition_model(corpus, current_page, damping_factor)
        pages = list(model.keys())
        weights = list(model.values())
        current_page = random.choices(pages, weights=weights)[0]
        page_counts[current_page] += 1
    page_ranks = {page: count / n for page, count in page_counts.items()}
    return page_ranks

def iterate_pagerank(corpus, damping_factor):
    num_pages = len(corpus)
    page_ranks = {page: 1 / num_pages for page in corpus}
    new_ranks = {}
    adjusted_corpus = {}
    for page in corpus:
        if not corpus[page]:
            adjusted_corpus[page] = set(corpus.keys())
        else:
            adjusted_corpus[page] = corpus[page]
    base_value = (1 - damping_factor) / num_pages
    while True:
        for page in corpus:
            total_link_weight = 0
            for p in corpus:
                if page in adjusted_corpus[p]:
                    total_link_weight += page_ranks[p] / len(adjusted_corpus[p])
            new_ranks[page] = base_value + (damping_factor * total_link_weight)
        converged = True
        for page in corpus:
            if abs(new_ranks[page] - page_ranks[page]) > 0.001:
                converged = False
                break
        page_ranks = new_ranks.copy()
        if converged:
            break
    return page_ranks

if __name__ == "__main__":
    main()
