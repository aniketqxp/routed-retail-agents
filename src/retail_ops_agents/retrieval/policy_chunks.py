from pathlib import Path

from pydantic import BaseModel

SECTION_MARKER = "\n## "


class PolicyChunk(BaseModel):
    source: str
    section: str
    text: str


def chunk_policy(source: str, markdown: str) -> list[PolicyChunk]:
    """Split a policy document into one chunk per level-2 section.

    Each chunk is prefixed with the document title so a section such as
    "Ownership" still embeds near queries about its parent topic.
    """
    head, *sections = markdown.split(SECTION_MARKER)
    title = head.strip().removeprefix("# ").strip()
    chunks = []
    for section in sections:
        heading, _, body = section.partition("\n")
        chunks.append(
            PolicyChunk(
                source=source,
                section=heading.strip(),
                text=f"{title}: {heading.strip()}\n{body.strip()}",
            )
        )
    return chunks


def load_policy_chunks(policy_dir: Path) -> list[PolicyChunk]:
    """Chunk every markdown file in policy_dir, in filename order."""
    chunks: list[PolicyChunk] = []
    for path in sorted(policy_dir.glob("*.md")):
        chunks.extend(chunk_policy(path.name, path.read_text(encoding="utf-8")))
    return chunks
