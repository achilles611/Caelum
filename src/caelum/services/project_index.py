from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import re


TEXT_EXTENSIONS = {
    ".bat",
    ".c",
    ".cfg",
    ".cmd",
    ".cpp",
    ".css",
    ".go",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".json",
    ".md",
    ".ps1",
    ".py",
    ".rb",
    ".rs",
    ".rtf",
    ".sh",
    ".sql",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".yaml",
    ".yml",
}

SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    "__pycache__",
    "data",
    "node_modules",
    "audio",
    "tools",
    "vosk",
    "whisper.cpp",
    "piper",
}


@dataclass
class IndexSummary:
    document_count: int
    roots: list[str]
    output_path: Path


@dataclass
class SearchHit:
    path: str
    score: int
    excerpt: str
    modified_utc: str


class ProjectIndexService:
    """Builds a lightweight local text index for project files."""

    def __init__(
        self,
        index_path: Path,
        max_file_size_bytes: int = 256_000,
        max_documents: int = 500,
        max_excerpt_chars: int = 4000,
    ) -> None:
        self.index_path = index_path
        self.max_file_size_bytes = max_file_size_bytes
        self.max_documents = max_documents
        self.max_excerpt_chars = max_excerpt_chars
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

    def build_index(self, roots: list[str]) -> IndexSummary:
        documents: list[dict[str, object]] = []

        for root_string in roots:
            root = Path(root_string)
            if not root.exists():
                continue

            for file_path in self._iter_files(root):
                if len(documents) >= self.max_documents:
                    break

                text = self._read_text_excerpt(file_path)
                if not text:
                    continue

                stat = file_path.stat()
                documents.append(
                    {
                        "path": str(file_path),
                        "size_bytes": stat.st_size,
                        "modified_utc": datetime.fromtimestamp(
                            stat.st_mtime,
                            tz=timezone.utc,
                        ).isoformat(),
                        "text": text,
                    }
                )

        payload = {
            "generated_utc": datetime.now(tz=timezone.utc).isoformat(),
            "roots": roots,
            "documents": documents,
        }
        self.index_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

        return IndexSummary(
            document_count=len(documents),
            roots=roots,
            output_path=self.index_path,
        )

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        tokens = self._tokenize(query)
        hits: list[SearchHit] = []
        for score, document in self._rank_documents(query=query, prefer_code=False, limit=limit):
            text = str(document.get("text", ""))
            path = str(document.get("path", ""))
            excerpt = self._make_excerpt(text, tokens)
            hits.append(
                SearchHit(
                    path=path,
                    score=score,
                    excerpt=excerpt,
                    modified_utc=str(document.get("modified_utc", "")),
                )
            )
        return hits

    def build_context(self, query: str, limit: int = 4) -> str:
        ranked_documents = self._rank_documents(query=query, prefer_code=True, limit=limit)
        if not ranked_documents:
            return ""

        chunks = []
        for score, document in ranked_documents:
            path = str(document.get("path", ""))
            text = str(document.get("text", "")).strip()
            modified_utc = str(document.get("modified_utc", ""))
            chunks.append(
                f"File: {path}\nModified: {modified_utc}\nScore: {score}\nContext:\n{text}"
            )
        return "\n\n---\n\n".join(chunks)

    def has_index(self) -> bool:
        return self.index_path.exists()

    def _load_index(self) -> dict[str, object]:
        if not self.index_path.exists():
            return {"generated_utc": "", "roots": [], "documents": []}

        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _iter_files(self, root: Path) -> list[Path]:
        files: list[Path] = []
        for file_path in root.rglob("*"):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            if any(part in SKIP_DIR_NAMES for part in file_path.parts):
                continue
            if file_path.stat().st_size > self.max_file_size_bytes:
                continue
            files.append(file_path)
            if len(files) >= self.max_documents:
                break
        return files

    def _read_text_excerpt(self, path: Path) -> str:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return ""

        if "\x00" in text:
            return ""

        normalized = text.replace("\r\n", "\n").strip()
        if not normalized:
            return ""

        return normalized[: self.max_excerpt_chars]

    @staticmethod
    def _tokenize(query: str) -> list[str]:
        return [token for token in re.findall(r"[a-zA-Z0-9_]{2,}", query.lower())]

    def _rank_documents(
        self,
        query: str,
        prefer_code: bool,
        limit: int,
    ) -> list[tuple[int, dict[str, object]]]:
        payload = self._load_index()
        documents = payload.get("documents", [])
        tokens = self._tokenize(query)
        if not tokens:
            return []

        ranked: list[tuple[int, dict[str, object]]] = []
        for document in documents:
            text = str(document.get("text", ""))
            path = str(document.get("path", ""))
            lowered_path = path.lower()
            haystack = f"{lowered_path}\n{text.lower()}"
            score = sum(haystack.count(token) for token in tokens)
            if score <= 0:
                continue

            if prefer_code:
                if "\\src\\" in lowered_path or lowered_path.endswith(".py"):
                    score += 20
                if "\\config\\" in lowered_path or lowered_path.endswith((".yaml", ".yml", ".json", ".toml")):
                    score += 10
                if lowered_path.endswith(".md"):
                    score -= 5

            ranked.append((score, document))

        ranked.sort(
            key=lambda item: (-item[0], str(item[1].get("path", "")).lower())
        )
        return ranked[:limit]

    @staticmethod
    def _make_excerpt(text: str, tokens: list[str], excerpt_length: int = 500) -> str:
        lowered = text.lower()
        first_index = min(
            (lowered.find(token) for token in tokens if lowered.find(token) >= 0),
            default=0,
        )
        start = max(first_index - 120, 0)
        end = min(start + excerpt_length, len(text))
        return text[start:end].strip()
