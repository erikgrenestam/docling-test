"""
Converts a PDF with Docling and saves every detected picture as a PNG.

Usage:
    python save_images.py <path_to_pdf> [output_dir]

Example:
    python save_images.py evolving-business.pdf images_out
"""

import sys
import os
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.document import PictureItem


def save_pictures(pdf_path: str, output_dir: str = "images_out") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = False
    pipeline_options.do_picture_description = False
    pipeline_options.images_scale = 2.0
    pipeline_options.generate_picture_images = True
    pipeline_options.accelerator_options = AcceleratorOptions(
        num_threads=8,
        device=AcceleratorDevice.CUDA,
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )

    print(f"Converting '{pdf_path}' ...")
    doc = converter.convert(pdf_path).document

    saved = 0
    for item, _level in doc.iterate_items():
        if not isinstance(item, PictureItem):
            continue

        image = item.get_image(doc)
        if image is None:
            continue

        # Build a filename from the item's self_ref (e.g. "#/pictures/3")
        ref_slug = item.self_ref.lstrip("#/").replace("/", "_")
        page_no = item.prov[0].page_no if item.prov else 0
        filename = out / f"page{page_no:03d}_{ref_slug}.png"

        image.save(filename, format="PNG")
        description = (
            item.meta.description.text
            if item.meta and item.meta.description
            else "(no description)"
        )
        print(f"  Saved {filename}  —  {description}")
        saved += 1

    print(f"\nDone. {saved} picture(s) saved to '{out}/'.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <path_to_pdf> [output_dir]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not os.path.isfile(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        sys.exit(1)

    output_dir = sys.argv[2] if len(sys.argv) > 2 else "images_out"
    save_pictures(pdf_path, output_dir)
