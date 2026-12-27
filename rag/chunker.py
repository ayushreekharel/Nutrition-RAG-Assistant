"""
rag/chunker.py: Split the text into chunks with 5 strategies (fixed_256/512/1024, recursive, enriched).
Run: python -m rag.chunker
"""

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Strategy settings -------------------------------------------------------
# chunk_size / chunk_overlap are measured in CHARACTERS (the splitter's default
# length function is len()). 512 characters is roughly 80-100 words.
#
# Overlap repeats the end of one chunk at the start of the next, so a sentence
# that falls on a boundary is not lost from both chunks. ~10% is a common rule.
#
# "fixed" strategies only split on spaces, so they cut text into roughly equal
# pieces regardless of paragraphs or sentences (only avoiding cutting words in half).
# "recursive" first tries to split at paragraph breaks, then line breaks, then
# sentence ends, and only then at spaces, so chunks follow the text's natural
# structure. That is the difference these experiments measure.
FIXED_SEPARATORS = [" ", ""]
RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]  # paragraph, line, sentence, word

STRATEGIES = {
    "fixed_256":  {"chunk_size": 256,  "chunk_overlap": 30,  "separators": FIXED_SEPARATORS},
    "fixed_512":  {"chunk_size": 512,  "chunk_overlap": 50,  "separators": FIXED_SEPARATORS},  # baseline
    "fixed_1024": {"chunk_size": 1024, "chunk_overlap": 100, "separators": FIXED_SEPARATORS},
    "recursive":  {"chunk_size": 512,  "chunk_overlap": 50,  "separators": RECURSIVE_SEPARATORS},
    "enriched":   {"chunk_size": 512,  "chunk_overlap": 50,  "separators": RECURSIVE_SEPARATORS},
}

# Matches ONLY the label lines written by data/loader.py, e.g.
# "[USDA Guidelines - Page 31]". It is deliberately strict: scraped web pages
# can contain their own bracketed lines (e.g. "[Quiz] ..."), and a loose
# pattern would mistake those for new sources and break the citations.
LABEL_PATTERN = re.compile(
    r"^\[(USDA Guidelines - Page \d+|WHO Healthy Diet Fact Sheet|Harvard Nutrition Source - [A-Za-z ]+)\]$"
)


def split_into_sections(full_text):
    """
    Cut the combined text at every label line.
    Returns a list of (label, section_text) pairs.

    We chunk each section separately (instead of the whole text at once) so
    that a chunk can never contain text from two different pages/sources.
    That keeps every chunk's citation correct.
    """
    sections = []  # list of [label, list_of_lines]
    for line in full_text.split("\n"):
        match = LABEL_PATTERN.match(line)
        if match:
            # A label line starts a new section.
            sections.append([match.group(1), []])
        elif sections:
            # Any other line belongs to the most recent section.
            sections[-1][1].append(line)

    result = []
    for label, lines in sections:
        result.append((label, "\n".join(lines).strip()))
    return result


def parse_label(label):
    """'USDA Guidelines - Page 31' -> ('USDA Guidelines', 31)."""
    page_match = re.search(r"Page (\d+)", label)
    if page_match:
        return "USDA Guidelines", int(page_match.group(1))
    if label.startswith("Harvard"):
        return "Harvard Nutrition Source", None
    return label, None  # e.g. "WHO Healthy Diet Fact Sheet"


def guess_topic(label, section_text):
    """
    Short topic string for the 'enriched' prefix.
    - Harvard labels already contain the topic ("... - Protein").
    - USDA pages start with a running header such as
      "Dietary Guidelines for Americans, 2020-2025 | Chapter 1: Nutrition and
      Health Across the Lifespan | Page 18", so we keep the chapter/section part.
    - Otherwise (WHO, USDA front matter) fall back to the first line.
    Kept deliberately simple: it doesn't need to be perfect to help retrieval.
    """
    if label.startswith("Harvard"):
        return label.split(" - ", 1)[1]
    first_line = section_text.split("\n", 1)[0]
    if label.startswith("USDA") and "|" in first_line:
        # Return the first header part that isn't the book title or the page
        # number, e.g. "Chapter 1: Nutrition and Health Across the Lifespan".
        for part in first_line.split("|"):
            part = part.strip()
            if part and not part.startswith("Dietary Guidelines") and not part.startswith("Page"):
                return part
    return first_line[:80]


def chunk_text(full_text, strategy):
    """Split the full text with one strategy. Returns a list of chunk dicts."""
    settings = STRATEGIES[strategy]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"],
        separators=settings["separators"],
    )

    chunks = []
    for label, section_text in split_into_sections(full_text):
        source, page = parse_label(label)
        topic = guess_topic(label, section_text)

        for piece in splitter.split_text(section_text):
            embed_text = piece
            if strategy == "enriched":
                # The prefix ONLY goes into embed_text (see module docstring).
                where = f"{source}, Page {page}" if page else source
                embed_text = f"Source: {where} | Topic: {topic}\n{piece}"

            chunks.append({
                # Zero-padded number so IDs sort nicely ("_0042").
                "id": f"{strategy}_{len(chunks):04d}",
                "text": piece,
                "embed_text": embed_text,
                "source": source,
                "page": page,
                "label": label,
                "strategy": strategy,
            })
    return chunks


if __name__ == "__main__":
    from data.loader import load_text

    text = load_text()
    for name in STRATEGIES:
        chunks = chunk_text(text, name)
        avg_len = sum(len(c["text"]) for c in chunks) / len(chunks)
        print(f"{name:<11} {len(chunks):>5} chunks   avg {avg_len:.0f} chars")

    # Show one enriched chunk so you can see the text vs embed_text difference.
    example = chunk_text(text, "enriched")[100]
    print("\n--- Example enriched chunk ---")
    print("embed_text:\n", example["embed_text"][:300])
    print("\ntext (what the LLM sees):\n", example["text"][:300])
