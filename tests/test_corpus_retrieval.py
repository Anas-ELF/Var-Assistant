import pytest

from var_assistant.corpus import Page, build_chunks, full_laws_text, law_by_page, law_pages
from var_assistant.retrieval import TfidfRetriever


def test_only_pages_of_laws_1_to_17_are_kept(pages):
    kept = [(page.number, law) for page, law, _ in law_pages(pages)]
    assert kept == [(23, 1), (55, 11), (56, 11), (60, 12), (63, 12)]  # page 10 (notes) and 80 (Law 18) dropped


def test_page_without_header_inherits_previous_law(pages):
    assert law_by_page(build_chunks(pages))[56] == 11


def test_chunks_overlap_and_cover_the_whole_page():
    page = Page(23, "Law 1 | The Field of Play\n" + " ".join(f"w{i}" for i in range(250)))
    chunks = build_chunks([page], chunk_words=100, overlap=20)
    words = page.text.split()
    assert len(words) == 257 and len(chunks) == 3  # chunks start at words 0, 80 and 160
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert chunks[1].text.split()[0] == words[80]  # second chunk starts 100 - 20 words later
    assert chunks[-1].text.split()[-1] == words[-1]


@pytest.mark.parametrize(("size", "overlap"), [(100, 100), (100, -1)])
def test_invalid_overlap_is_rejected(size, overlap):
    with pytest.raises(ValueError):
        build_chunks([], chunk_words=size, overlap=overlap)


def test_full_text_tags_pdf_pages(pages):
    text = full_laws_text(pages)
    assert "PDF page 55" in text
    assert "PDF page 80" not in text


def test_tfidf_finds_the_offside_page(pages):
    hits = TfidfRetriever(build_chunks(pages)).search("the attacker was in an offside position", k=2)
    assert hits[0].chunk.law == 11
    assert hits[0].score >= hits[1].score


def test_empty_corpus_gives_a_clear_error():
    with pytest.raises(ValueError, match="corpus is empty"):
        TfidfRetriever([])
