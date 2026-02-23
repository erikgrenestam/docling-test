"""
Local test script for the DoclingPdfParser.

Usage:
    python test_docling_parser_local.py <path_to_pdf>

Example:
    python test_docling_parser_local.py ./my_document.pdf
"""

import asyncio
import sys
import os
from docling_parser  import DoclingPdfParser
import logging

async def main(pdf_path: str = 'evolving-business.pdf'):
    parser = DoclingPdfParser(
        describe_pictures=True,  # Set to False to skip Granite picture descriptions
        num_threads=8,
    )

    with open(pdf_path, "rb") as f:
        # Give the file object a .name attribute (open() does this automatically)
        page_count = 0
        async for page in parser.parse(f):
            page_count += 1
            print("=" * 80)
            print(f"CHUNK {page_count}")
            print(f"  Page number : {page.page_num}")
            print(f"  Offset      : {page.offset}")
            print(f"  Text length : {len(page.text)} chars")
            print("-" * 80)
            print(page.text)
            print()

    print("=" * 80)
    print(f"Total chunks yielded: {page_count}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not os.path.isfile(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        sys.exit(1)

    asyncio.run(main(pdf_path))