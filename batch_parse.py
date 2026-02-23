"""
Batch-parse multiple PDFs, printing Page text and images for each.

Usage:
    python batch_parse.py <pdf1> <pdf2> ...
    python batch_parse.py *.pdf

The VLM model is loaded once and reused across all documents.
"""

import asyncio
import glob
import logging
import os
import sys

from docling_parser import DoclingPdfParser


async def main(pdf_paths: list[str]):
    # Create the parser once so the VLM model is loaded only once
    parser = DoclingPdfParser(
        describe_pictures=True,
        num_threads=8,
    )

    for pdf_path in pdf_paths:
        print("=" * 80)
        print(f"FILE: {pdf_path}")
        print("=" * 80)

        with open(pdf_path, "rb") as f:
            chunk_count = 0
            async for page in parser.parse(f):
                chunk_count += 1
                print(f"\n--- Chunk {chunk_count} | Page {page.page_num} | "
                      f"{len(page.text)} chars ---")
                print(page.text)

                if page.images:
                    print(f"  Images ({len(page.images)}):")
                    for img in page.images:
                        print(f"    - {img.filename} (page {img.page_num}, "
                              f"fig={img.figure_id}, bbox={img.bbox})")

        print(f"\nTotal chunks for {pdf_path}: {chunk_count}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <pdf1> [pdf2] ...")
        sys.exit(1)

    # Expand globs (useful on Windows where the shell doesn't expand them)
    paths: list[str] = []
    for arg in sys.argv[1:]:
        expanded = glob.glob(arg)
        if expanded:
            paths.extend(expanded)
        else:
            paths.append(arg)

    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        for p in missing:
            print(f"Error: File not found: {p}")
        sys.exit(1)

    asyncio.run(main(paths))
