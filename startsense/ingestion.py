"""Local document ingestion with traceable source locations."""
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf", ".py", ".cs", ".js", ".ts", ".sql", ".json", ".yaml", ".yml"}
SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__", "artifacts", "data", "secrets"}
MAX_BYTES = 8 * 1024 * 1024

@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int | None
    start: int
    end: int
    text: str

    def as_dict(self):
        return asdict(self)

def chunk_text(text, source, page=None, size=640, overlap=100):
    """Character windows, split near whitespace, preserving offsets in extracted text."""
    if not 0 <= overlap < size or size < 32:
        raise ValueError("Require size >= 32 and 0 <= overlap < size")
    chunks = []
    cursor = 0
    while cursor < len(text):
        end = min(len(text), cursor + size)
        if end < len(text):
            boundary = text.rfind(" ", cursor + size // 2, end)
            newline = text.rfind("\n", cursor + size // 2, end)
            if max(boundary, newline) > cursor:
                end = max(boundary, newline)
        raw = text[cursor:end]
        part = raw.strip()
        if part:
            start = cursor + len(raw) - len(raw.lstrip())
            stop = start + len(part)
            key = sha256(f"{source}:{page}:{start}:{stop}:".encode() + part.encode()).hexdigest()[:20]
            chunks.append(Chunk(key, source, page, start, stop, part))
        if end == len(text):
            break
        cursor = max(cursor + 1, end - overlap)
    return chunks

def ingest(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Corpus directory missing: {root}")
    chunks, skipped = [], []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(x.startswith(".") or x in SKIP for x in rel.parts):
            continue
        if p.is_symlink() or not p.is_file() or p.suffix.lower() not in SUPPORTED:
            continue
        if not p.resolve().is_relative_to(root):
            continue
        name = rel.as_posix()
        if p.stat().st_size > MAX_BYTES:
            skipped.append((name, "exceeds 8 MB limit"))
            continue
        try:
            if p.suffix.lower() == ".pdf":
                from pypdf import PdfReader
                reader = PdfReader(p)
                if reader.is_encrypted:
                    skipped.append((name, "encrypted PDF"))
                    continue
                pages = [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
            else:
                pages = [(None, p.read_text(encoding="utf-8-sig"))]
            count = 0
            for page, text in pages:
                pieces = chunk_text(text, name, page)
                chunks.extend(pieces)
                count += len(pieces)
            if not count:
                skipped.append((name, "no extractable text (OCR not implemented)"))
        except (OSError, ValueError, UnicodeError) as exc:
            skipped.append((name, str(exc)))
        except Exception as exc:
            if p.suffix.lower() != ".pdf":
                raise
            skipped.append((name, f"PDF extraction failed: {type(exc).__name__}"))
    if not chunks:
        raise ValueError("No extractable documents found")
    return chunks, skipped
