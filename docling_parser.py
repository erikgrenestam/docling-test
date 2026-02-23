import html
import io
import logging
import os
import uuid
from collections.abc import AsyncGenerator
from enum import Enum
from typing import IO, Optional
from abc import ABC

from docling_core.types.io import DocumentStream
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer, ChunkingSerializerProvider
from docling_core.transforms.serializer.base import BaseAnnotationSerializer, BaseDocSerializer, SerializationResult
from docling_core.transforms.serializer.common import create_ser_result
from docling_core.transforms.serializer.markdown import MarkdownAnnotationSerializer, MarkdownPictureSerializer
from docling_core.types.doc.document import DocItem, PictureItem, DoclingDocument
from docling.document_converter import DocumentConverter, PdfFormatOption
import tiktoken
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    PictureDescriptionVlmEngineOptions,
)
from docling.datamodel.pipeline_options_vlm_model import ResponseFormat, TransformersModelType
from docling.datamodel.stage_model_specs import VlmModelSpec, EngineModelConfig
from docling.datamodel.vlm_engine_options import AutoInlineVlmEngineOptions
from docling.models.inference_engines.vlm.base import VlmEngineType

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from typing_extensions import override

import base64
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

logger = logging.getLogger("scripts")



@dataclass
class ImageOnPage:
    bytes: bytes
    bbox: tuple[float, float, float, float]  # Pixels
    filename: str
    figure_id: str
    page_num: int  # 0-indexed
    placeholder: str  # HTML placeholder in page text, e.g. '<figure id="fig_..."></figure>'
    mime_type: str = "image/png"  # Set by parser; default assumes PNG rendering
    url: Optional[str] = None
    title: str = ""
    embedding: Optional[list[float]] = None
    description: Optional[str] = None

    def to_skill_payload(
        self,
        file_name: str,
        *,
        include_bytes_base64: bool = True,
    ) -> dict[str, Any]:
        data = asdict(self)

        # Remove raw bytes to keep payload lean (and JSON-friendly without extra handling).
        data.pop("bytes", None)

        # Optionally include base64-encoded bytes for skills that need it
        if include_bytes_base64:
            b = self.bytes if isinstance(self.bytes, (bytes, bytearray)) else b""
            data["bytes_base64"] = base64.b64encode(b).decode("utf-8")

        data["document_file_name"] = file_name
        return data

    @classmethod
    def from_skill_payload(cls, data: dict[str, Any]) -> tuple["ImageOnPage", str]:
        # Decode base64 image data (optional - may be omitted if already persisted to blob)
        bytes_base64 = data.get("bytes_base64")
        if bytes_base64:
            try:
                raw_bytes = base64.b64decode(bytes_base64)
            except Exception as exc:  # pragma: no cover - defensive
                raise ValueError("Invalid bytes_base64 image data") from exc
        else:
            raw_bytes = b""  # Empty bytes if not provided (already uploaded to blob)

        # page_num may arrive as str; coerce
        try:
            page_num = int(data.get("page_num") or 0)
        except Exception:
            page_num = 0

        # bbox may arrive as list; coerce into tuple
        bbox_val = data.get("bbox")
        if isinstance(bbox_val, list) and len(bbox_val) == 4:
            bbox = tuple(bbox_val)  # type: ignore[assignment]
        else:
            bbox = (0, 0, 0, 0)

        filename = data.get("filename")
        figure_id = data.get("figure_id")
        placeholder = data.get("placeholder")
        if filename is None:
            raise ValueError("filename is required")
        if figure_id is None:
            raise ValueError("figure_id is required for ImageOnPage deserialization")

        # Generate placeholder if not provided
        if placeholder is None:
            placeholder = f'<figure id="{figure_id}"></figure>'

        image = cls(
            bytes=raw_bytes,
            bbox=bbox,
            page_num=page_num,
            filename=filename,
            figure_id=figure_id,
            placeholder=placeholder,
            mime_type=data.get("mime_type") or "image/png",
            title=data.get("title") or "",
            description=data.get("description"),
            url=data.get("url"),
        )
        return image, data.get("document_file_name", "")



@dataclass
class Page:
    """
    A single page from a document

    Attributes:
        page_num (int): Page number (0-indexed)
        offset (int): If the text of the entire Document was concatenated into a single string, the index of the first character on the page. For example, if page 1 had the text "hello" and page 2 had the text "world", the offset of page 2 is 5 ("hellow")
        text (str): The text of the page
    """

    page_num: int
    offset: int
    text: str
    images: list[ImageOnPage] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    """Semantic chunk emitted by the splitter (may originate wholly within one page
    or be the result of a cross-page merge / trailing fragment carry-forward).

    Attributes:
        page_num (int): Logical source page number (0-indexed) for the originating
            portion of content. For merged content spanning pages we keep the earliest
            contributing page number for stable attribution.
        text (str): Textual content of the chunk.
        images (list[ImageOnPage]): Images associated with this chunk, if any.
    """

    page_num: int
    text: str
    images: list[ImageOnPage] = field(default_factory=list)


class Parser(ABC):
    """
    Abstract parser that parses content into Page objects
    """

    async def parse(self, content: IO) -> AsyncGenerator[Page, None]:
        if False:
            yield  # pragma: no cover - this is necessary for mypy to type check


class AnnotationPictureSerializer(MarkdownPictureSerializer):
    """Picture serializer that emits classification, molecule, and description annotations."""

    @override
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        text_parts: list[str] = []

        if item.meta is not None:
            if item.meta.classification is not None:
                main_pred = item.meta.classification.get_main_prediction()
                if main_pred is not None:
                    text_parts.append(f"Picture type: {main_pred.class_name}")

            if item.meta.molecule is not None:
                text_parts.append(f"SMILES: {item.meta.molecule.smi}")


        text_res = "\n".join(text_parts)
        text_res = doc_serializer.post_process(text=text_res)
        return create_ser_result(text=text_res, span_source=item)


class NoImgAnnotationSerializer(MarkdownAnnotationSerializer):
    """Annotation serializer that suppresses picture-specific annotations.

    Works in tandem with AnnotationPictureSerializer: picture metadata
    (classification, molecule, description) is already emitted by that
    serializer, so we skip it here to avoid duplication.
    """

    @override
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        if isinstance(item, PictureItem):
            return create_ser_result(text="", span_source=item)
        return super().serialize(item=item, doc=doc, **kwargs)


class ImgAnnotationSerializerProvider(ChunkingSerializerProvider):
    """Serializer provider that uses AnnotationPictureSerializer for richer image output."""

    def get_serializer(self, doc: DoclingDocument) -> BaseDocSerializer:
        return ChunkingDocSerializer(
            doc=doc,
            picture_serializer=AnnotationPictureSerializer(),
            annotation_serializer=NoImgAnnotationSerializer(),
            table_serializer=MarkdownTableSerializer()
        )


class DoclingPdfParser(Parser):
    """
    Concrete parser backed by the Docling library that can parse PDFs into pages.
    Supports table extraction and in-place figure descriptions using the
    Granite Vision model (granite_picture_description).

    To learn more, please visit https://github.com/docling-project/docling
    """

    def __init__(
        self,
        describe_pictures: bool = True,
        picture_description_prompt: str = "The image is related to the Danish economy. Describe the image in three sentences. Be concise and accurate.",
        num_threads: int = 4,
    ):
        # Set up the tokenizer and chunker
        tokenizer = OpenAITokenizer(
            tokenizer=tiktoken.get_encoding("o200k_base"),
            max_tokens=128 * 1024,  # context window length required for OpenAI tokenizers
        )
        self.chunker = HybridChunker(
            tokenizer=tokenizer,
            serializer_provider=ImgAnnotationSerializerProvider(),
        )

        self.tokenizer = tokenizer

        # Configure the PDF pipeline
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = True
        pipeline_options.generate_parsed_pages = False

        # Enable picture descriptions using the Granite Vision model
        # This causes descriptions to be generated and inserted in-place
        # in the document's content during conversion
        if describe_pictures:
            pipeline_options.do_picture_description = True
            smolvlm_500m_spec = VlmModelSpec(
                name="SmolVLM-500M-Instruct",
                default_repo_id="HuggingFaceTB/SmolVLM-500M-Instruct",
                prompt=picture_description_prompt,
                response_format=ResponseFormat.PLAINTEXT,
                engine_overrides={
                    VlmEngineType.TRANSFORMERS: EngineModelConfig(
                        torch_dtype="bfloat16",
                        extra_config={
                            "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                        },
                    ),
                },
            )
            pic_desc_options = PictureDescriptionVlmEngineOptions(
                model_spec=smolvlm_500m_spec,
                engine_options=AutoInlineVlmEngineOptions(),
            )
            pic_desc_options.prompt = picture_description_prompt
            pic_desc_options.batch_size = 4
            pipeline_options.picture_description_options = pic_desc_options
            pipeline_options.images_scale = 2.0
            pipeline_options.generate_picture_images = True

        pipeline_options.accelerator_options = AcceleratorOptions(
            num_threads=num_threads,
            device=AcceleratorDevice.CUDA,
        )

        self.doc_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options,
                                                 backend=PyPdfiumDocumentBackend)
            }
        )

    async def parse(self, content: IO) -> AsyncGenerator[Page, None]:
        file_name = getattr(content, "name", "unknown_file")
        logger.info("Extracting text from '%s' using Docling PDF parser", file_name)

        try:
            content.seek(0)
        except Exception:
            pass

        try:
            buf = io.BytesIO(content.read())
            source = DocumentStream(name=file_name, stream=buf)
            result = self.doc_converter.convert(source)
            doc = result.document

            # Prepend "Picture description: " label to pipeline-generated descriptions
            for item, _level in doc.iterate_items():
                if isinstance(item, PictureItem) and item.meta and item.meta.description:
                    item.meta.description.text = f"Picture description: {item.meta.description.text}"

            chunk_iter = self.chunker.chunk(dl_doc=doc)

            offset = 0
            chunk_max_len = 0
            for chunk in chunk_iter:
                # contextualize() returns the chunk text with surrounding
                # headings/context prepended, preserving in-place figure
                # descriptions and table markdown
                enriched_text = self.chunker.contextualize(chunk=chunk)
                n_tokens = len(self.tokenizer.tokenize(enriched_text))
                if n_tokens > chunk_max_len:
                    chunk_max_len = n_tokens
                # Determine the page number from the first provenance item
                # Docling uses 1-based page numbers; the app uses 0-based
                page_num = 0
                if chunk.meta and chunk.meta.doc_items:
                    first_item = chunk.meta.doc_items[0]
                    if first_item.prov and len(first_item.prov) > 0:
                        page_num = first_item.prov[0].page_no

                yield Page(page_num=page_num, offset=offset, text=enriched_text)
                offset += len(enriched_text)
                logger.debug(f"{i}\t{n_tokens}\t{repr(enriched_text[:100])}...")

            logger.info(f"Longest chunk yielded: {chunk_max_len} tokens")
            logger.info(f"Model max length: {self.tokenizer.model_max_length}")

        except Exception as e:
            logger.error("Error parsing PDF with Docling for file '%s': %s", file_name, e)
            raise

