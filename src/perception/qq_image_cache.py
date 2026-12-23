"""Resolve images referenced by QQ history records to local cache files."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".bmp",
}
_IMAGE_TOKEN = re.compile(r"\[image\]\s+([^\[\]\s]+)", re.IGNORECASE)
_HASH = re.compile(r"([0-9a-f]{16,})", re.IGNORECASE)
_THUMBNAIL_SUFFIX = re.compile(r"_(?:720|0|thumb|tmb)$", re.IGNORECASE)


@dataclass(frozen=True)
class ImageReference:
    message_id: str
    group_id: str
    timestamp: str
    text_label: str
    label_confidence: str
    image_token: str
    image_hash: str
    extension: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def extract_image_references(
    records: Iterable[Mapping[str, object]],
    *,
    group_id: str,
) -> list[ImageReference]:
    """Extract one reference per image in each message's current text."""
    references: list[ImageReference] = []
    seen: set[tuple[str, str]] = set()
    for record in records:
        text = str(record.get("text", ""))
        for match in _IMAGE_TOKEN.finditer(text):
            token = match.group(1)
            hash_match = _HASH.search(token)
            if not hash_match:
                continue
            image_hash = hash_match.group(1).lower()
            key = (str(record.get("id", "")), image_hash)
            if key in seen:
                continue
            seen.add(key)
            suffix = Path(token).suffix.lower()
            references.append(
                ImageReference(
                    message_id=str(record.get("id", "")),
                    group_id=group_id,
                    timestamp=str(record.get("time", "")),
                    text_label=str(record.get("label", "")),
                    label_confidence=str(record.get("confidence", "")),
                    image_token=token,
                    image_hash=image_hash,
                    extension=suffix if suffix in IMAGE_EXTENSIONS else "",
                )
            )
    return references


class QQImageCacheIndex:
    """Index QQ image cache files by hash-like filename stem."""

    def __init__(self, roots: Sequence[str | Path]) -> None:
        self.roots = [Path(root).expanduser() for root in roots]
        existing = [root for root in self.roots if root.is_dir()]
        if not existing:
            raise FileNotFoundError(
                "No QQ image cache directory exists: "
                + ", ".join(str(root) for root in self.roots)
            )
        self.roots = existing
        self._index: dict[str, list[Path]] = {}
        self._build_index()

    def _build_index(self) -> None:
        for root in self.roots:
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                stem = path.stem.lower()
                aliases = {stem}
                base = _THUMBNAIL_SUFFIX.sub("", stem)
                aliases.add(base)
                for alias in aliases:
                    self._index.setdefault(alias, []).append(path)

    def _rank(self, path: Path, reference: ImageReference) -> tuple[int, int, int]:
        stem = path.stem.lower()
        extension = path.suffix.lower()
        exact_stem = int(stem == reference.image_hash)
        original = int(path.parent.name.lower() == "ori")
        thumbnail = int(path.parent.name.lower() == "thumb")
        thumbnail += int("_tmb" in stem or "_720" in stem or "_0" in stem)
        extension_match = int(extension == reference.extension)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        # Smaller sort keys are better: exact original file first, thumbnail last.
        return (
            thumbnail,
            -exact_stem,
            -(original * 2 + extension_match),
        )

    def resolve(self, reference: ImageReference) -> Path | None:
        candidates = self._index.get(reference.image_hash, [])
        if not candidates:
            return None
        return min(candidates, key=lambda path: self._rank(path, reference))

    @property
    def file_count(self) -> int:
        return sum(len(paths) for paths in self._index.values())


def file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
