from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    section: str
    text: str

    @property
    def searchable(self) -> str:
        # The heading carries meaning the body often omits, so it is indexed too.
        return f"{self.doc.replace('_', ' ')}. {self.section}. {self.text}"


def load_chunks(folder: Path, size: int = 500, overlap: int = 60) -> list[Chunk]:
    by_header = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")])
    by_size = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = []
    for path in sorted(Path(folder).glob("*.md")):
        parts = by_size.split_documents(by_header.split_text(path.read_text(encoding="utf-8")))
        for i, part in enumerate(parts):
            section = part.metadata.get("section") or part.metadata.get("title", "")
            chunks.append(Chunk(f"{path.stem}#{i}", path.stem, section, part.page_content))
    if not chunks:
        raise ValueError(f"no markdown documents found in {folder}")
    return chunks
