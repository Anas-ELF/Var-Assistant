"""Extract the Laws of the Game PDF into data/laws_pages.json (the PDF is not in the repo)."""

import argparse
import json
from pathlib import Path

from var_assistant.corpus import build_chunks, law_by_page, read_pdf_pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="path to the Laws of the Game PDF")
    parser.add_argument("--out", type=Path, default=Path("data/laws_pages.json"))
    args = parser.parse_args()

    pages = read_pdf_pages(args.pdf)
    chunks = build_chunks(pages)
    laws = sorted(set(law_by_page(chunks).values()))
    print(f"{len(pages)} PDF pages, {len(chunks)} passages, Laws found: {laws}")
    if laws != list(range(1, 18)):
        raise SystemExit("Laws 1-17 not all found: is this the 2026/27 English edition?")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps([{"page": p.number, "text": p.text} for p in pages], ensure_ascii=False))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
