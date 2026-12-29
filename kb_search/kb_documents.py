from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import frontmatter
import yaml
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from tokenizers import CompiledTokenizer, Tokenizer

TOKENIZER_NAME = "mixedbread-ai/mxbai-embed-large-v1"
MAX_MODEL_TOKENS = 512
TARGET_CHUNK_TOKENS = 380
CHUNK_OVERLAP_TOKENS = 50
TOKEN_SAFETY_MARGIN = 16

FRONTMATTER_FIELDS = (
    "description",
    "ms.topic",
    "ms.date",
    "audience",
    "appliesto",
)

H1_RE = re.compile(r"(?m)^#\s+(.+?)\s*#*\s*$")
KB_NUMBER_RE = re.compile(r"(?im)^\s*_?Original KB number:_?\s*(?:&nbsp;)?\s*(\d+)")

HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
    ("#####", "h5"),
    ("######", "h6"),
]

def _extract_frontmatter(text: str, source_path: str) -> tuple[dict[str, Any], str]:
    try:
        post = frontmatter.loads(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML frontmatter in {source_path}") from exc

    if not isinstance(post.metadata, dict):
        raise ValueError(f"Frontmatter must be a YAML mapping in {source_path}")

    return post.metadata, post.content


def _metadata_text(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return str(value)


def _article_title(frontmatter: dict[str, Any], body: str, source_path: str) -> str:
    title = frontmatter.get("title")
    if isinstance(title, str) and title.strip():
        return title.strip()

    match = H1_RE.search(body)
    if match:
        return match.group(1).strip()

    return Path(source_path).stem.replace("-", " ")


@lru_cache(maxsize=1)
def _load_tokenizer(tokenizer_name: str) -> CompiledTokenizer:
    return Tokenizer.from_pretrained(tokenizer_name).compile()


def _token_count(tokenizer: CompiledTokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True).ids)


def _section_heading(metadata: dict[str, Any]) -> str:
    return " > ".join(
        str(metadata[key]).strip()
        for key in ("h1", "h2", "h3", "h4", "h5", "h6")
        if metadata.get(key)
    )


def load_support_documents(
    source_dir: Path,
    *,
    tokenizer_name: str = TOKENIZER_NAME,
    tokenizer: CompiledTokenizer | None = None,
    max_model_tokens: int = MAX_MODEL_TOKENS,
    target_chunk_tokens: int = TARGET_CHUNK_TOKENS,
    chunk_overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[Document]:
    
    """Load all Markdown articles as one or more token-bounded LangChain Documents."""

    source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Support articles directory not found: {source_dir}")

    if tokenizer is None:
        tokenizer = _load_tokenizer(tokenizer_name)

    loader = DirectoryLoader(
        str(source_dir),
        glob="*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8-sig"},
        recursive=True,
        silent_errors=False,
    )
    loaded_articles = loader.load()
    loaded_articles.sort(
        key=lambda article: Path(article.metadata["source"])
        .resolve()
        .relative_to(source_dir)
        .as_posix()
        .casefold()
    )

    documents: list[Document] = []
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=True,
    )

    for article in loaded_articles:
        source_path = (
            Path(article.metadata["source"])
            .resolve()
            .relative_to(source_dir)
            .as_posix()
        )
        article_frontmatter, body = _extract_frontmatter(
            article.page_content, source_path
        )
        if not body.strip():
            raise ValueError(f"Article has no Markdown body: {source_path}")

        title = _article_title(article_frontmatter, body, source_path)
        
        path_parts = PurePosixPath(source_path).parts
        category = path_parts[0] if len(path_parts) > 1 else "root"

        article_metadata: dict[str, Any] = {
            "source_path": source_path,
            "title": title,
            "category": category,
        }
        for field in FRONTMATTER_FIELDS:
            if field in article_frontmatter and article_frontmatter[field] is not None:
                article_metadata[field] = _metadata_text(article_frontmatter[field])

        kb_match = KB_NUMBER_RE.search(body)
        if kb_match:
            article_metadata["kb_number"] = kb_match.group(1)

        whole_article = f"{title}\n\n{body.strip()}"
    
        if _token_count(tokenizer, whole_article) <= (max_model_tokens - TOKEN_SAFETY_MARGIN):
            chunks = [Document(page_content=whole_article, metadata=article_metadata)]
        else:
            chunks = []

            for section in markdown_splitter.split_text(body):
                heading = _section_heading(section.metadata)
                section_text = section.page_content.strip()
                if not section_text:
                    continue

                context_lines = [title]
                if heading:
                    context_lines.append(heading)
                context_prefix = "\n".join(context_lines) + "\n\n"

                content_budget = max_model_tokens - _token_count(tokenizer, context_prefix) - TOKEN_SAFETY_MARGIN
                
                if content_budget < 1:
                    raise ValueError(
                        f"Title/heading context leaves no room for content "
                        f"in {source_path}: {heading!r}"
                    )

                chunk_size = min(target_chunk_tokens, content_budget)
                overlap = min(chunk_overlap_tokens, chunk_size - 1)
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=overlap,
                    length_function=lambda text: _token_count(tokenizer, text),
                    separators=["\n\n", "\n", " ", ""],
                )
                section_metadata = {**article_metadata}
                if heading:
                    section_metadata["heading"] = heading
                section_document = Document(
                    page_content=section_text,
                    metadata=section_metadata,
                )
                chunks.extend(
                    Document(
                        page_content=context_prefix + chunk.page_content,
                        metadata=chunk.metadata,
                    )
                    for chunk in splitter.split_documents([section_document])
                )

        for chunk_index, chunk in enumerate(chunks):
            actual_tokens = _token_count(tokenizer, chunk.page_content)
            if actual_tokens > max_model_tokens:
                raise ValueError(
                    f"Generated chunk has {actual_tokens} tokens "
                    f"(limit {max_model_tokens}) in {source_path}"
                )

            chunk_id = f"{source_path}::{chunk_index:05d}"
            metadata = {
                **chunk.metadata,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
            }

            documents.append(
                Document(
                    id=chunk_id,
                    page_content=chunk.page_content,
                    metadata=metadata,
                )
            )

    return documents