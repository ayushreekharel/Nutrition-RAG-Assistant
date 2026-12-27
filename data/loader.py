"""
data/loader.py: Download the USDA PDF + WHO/Harvard pages, label each source, cache the text.
Run: python -m data.loader
"""

import os
import re

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

# --- Paths -------------------------------------------------------------------
# Build paths relative to THIS file, so the script works no matter which
# folder you run it from.
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(DATA_DIR, "usda_guidelines.pdf")
CACHE_PATH = os.path.join(DATA_DIR, "nutrition_text.txt")

# --- Source URLs ---------------------------------------------------------------
# Tried in order. The original health.gov link started returning 404 in 2026
# (the site moved to odphp.health.gov), so we fall back to the same PDF on
# the official dietaryguidelines.gov site.
USDA_URLS = [
    "https://health.gov/sites/default/files/2021-01/Dietary_Guidelines_for_Americans-2020-2025.pdf",
    "https://www.dietaryguidelines.gov/sites/default/files/2021-03/Dietary_Guidelines_for_Americans-2020-2025.pdf",
]
WHO_URL = "https://www.who.int/news-room/fact-sheets/detail/healthy-diet"
HARVARD_URLS = {
    "Protein": "https://nutritionsource.hsph.harvard.edu/what-should-you-eat/protein/",
    "Carbohydrates": "https://nutritionsource.hsph.harvard.edu/carbohydrates/",
    "Fats and Cholesterol": "https://nutritionsource.hsph.harvard.edu/what-should-you-eat/fats-and-cholesterol/",
    "What Should You Eat": "https://nutritionsource.hsph.harvard.edu/what-should-you-eat/",
}

# Some websites refuse requests that don't look like they come from a browser,
# so we send a normal browser "User-Agent" header.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; nutrition-rag-student-project)"}


# =============================================================================
# 1. USDA PDF
# =============================================================================
def download_usda_pdf():
    """Download the USDA PDF once. Returns True if the file is available."""
    if os.path.exists(PDF_PATH):
        print(f"USDA PDF already downloaded: {PDF_PATH}")
        return True

    for url in USDA_URLS:
        print(f"Downloading USDA Dietary Guidelines PDF from {url} (can be slow)...")
        try:
            # 120s timeout: these servers are sometimes very slow, and the
            # default (no timeout) can hang forever.
            response = requests.get(url, headers=HEADERS, timeout=120)
            response.raise_for_status()  # turn HTTP errors (404, 500...) into exceptions
            with open(PDF_PATH, "wb") as f:
                f.write(response.content)
            print(f"Saved PDF ({len(response.content) / 1e6:.1f} MB)")
            return True
        except requests.RequestException as e:
            print(f"  failed: {e}")

    print("\n" + "=" * 70)
    print("Could not download the USDA PDF automatically.")
    print("Please download it manually in your browser from:")
    print(f"  {USDA_URLS[-1]}")
    print("and save it as:")
    print(f"  {PDF_PATH}")
    print("Then run this script again.")
    print("=" * 70 + "\n")
    return False


def extract_usda_text():
    """Extract text page by page, adding a [USDA Guidelines - Page N] label."""
    reader = PdfReader(PDF_PATH)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""  # some pages (images) return None
        text = clean_text(text)
        # Skip near-empty pages (covers, blank pages): they would only create
        # useless chunks.
        if len(text.split()) < 20:
            continue
        # i starts at 0, humans count pages from 1.
        pages.append(f"[USDA Guidelines - Page {i + 1}]\n{text}")
    print(f"USDA: extracted {len(pages)} pages with text (of {len(reader.pages)})")
    return "\n\n".join(pages)


# =============================================================================
# 2 & 3. Web pages (WHO + Harvard)
# =============================================================================
def scrape_page(url):
    """Download a web page and return only its readable text (no HTML)."""
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    # Remove parts of the page that are not article content.
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()

    # Prefer the main article area if the page has one; otherwise use <body>.
    main = soup.find("main") or soup.find("article") or soup.body
    # separator="\n" keeps paragraphs on separate lines, which the
    # recursive chunker later uses as natural split points.
    text = main.get_text(separator="\n")
    return clean_text(text)


def clean_text(text):
    """Normalise whitespace so chunks are not full of blank lines/spaces."""
    # The USDA PDF stores its period character in a font pypdf can't decode,
    # so every "." comes out as the replacement character U+FFFD ("�"),
    # e.g. "U�S�". Turn it back into a period.
    text = text.replace("\ufffd", ".")
    # Table-of-contents "dot leaders" ("Introduction .........") are noise.
    text = re.sub(r"\.{4,}", " ", text)
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]        # drop empty lines
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)              # collapse repeated spaces
    return text


def get_web_text():
    """Scrape WHO + Harvard pages, each with a source label."""
    sections = []

    print("Scraping WHO fact sheet...")
    try:
        sections.append(f"[WHO Healthy Diet Fact Sheet]\n{scrape_page(WHO_URL)}")
    except requests.RequestException as e:
        print(f"  WARNING: WHO page failed: {e}")

    for topic, url in HARVARD_URLS.items():
        print(f"Scraping Harvard: {topic}...")
        try:
            sections.append(f"[Harvard Nutrition Source - {topic}]\n{scrape_page(url)}")
        except requests.RequestException as e:
            print(f"  WARNING: Harvard {topic} failed: {e}")

    return "\n\n".join(sections)


# =============================================================================
# Main entry point
# =============================================================================
def load_text(force_refresh=False):
    """
    Return the full combined text.
    Uses the cache file if it exists, so we only download/scrape once.
    Set force_refresh=True to rebuild the cache.
    """
    if os.path.exists(CACHE_PATH) and not force_refresh:
        with open(CACHE_PATH, encoding="utf-8") as f:
            return f.read()

    parts = []
    if download_usda_pdf():
        parts.append(extract_usda_text())
    parts.append(get_web_text())
    full_text = "\n\n".join(p for p in parts if p)

    # Only cache when the USDA part is present; otherwise a failed download
    # would be "frozen" into the cache and never retried.
    if os.path.exists(PDF_PATH):
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            f.write(full_text)
        print(f"Cached text to {CACHE_PATH}")
    return full_text


if __name__ == "__main__":
    text = load_text()
    # Quick summary so you can sanity-check the result.
    labels = re.findall(r"^\[(.+?)\]$", text, flags=re.MULTILINE)
    print(f"\nTotal words: {len(text.split()):,}")
    print(f"Labelled sections: {len(labels)}")
    print(f"  USDA pages:      {sum(l.startswith('USDA') for l in labels)}")
    print(f"  WHO sections:    {sum(l.startswith('WHO') for l in labels)}")
    print(f"  Harvard pages:   {sum(l.startswith('Harvard') for l in labels)}")
