from pathlib import Path

from retail_ops_agents.retrieval.policy_chunks import chunk_policy, load_policy_chunks

DOCUMENT = """# Returns and Refunds

## Standard return window
Thirty days with a receipt.

## Opened electronics
Fifteen days and a restocking fee.
"""


def test_chunker_emits_one_chunk_per_level_two_section() -> None:
    """REQ-02: policy documents are chunked by section."""
    chunks = chunk_policy("returns.md", DOCUMENT)

    assert [chunk.section for chunk in chunks] == ["Standard return window", "Opened electronics"]
    assert all(chunk.source == "returns.md" for chunk in chunks)


def test_chunk_text_carries_the_document_title() -> None:
    """REQ-02: a chunk is self-describing without its neighbours."""
    chunk = chunk_policy("returns.md", DOCUMENT)[1]

    assert chunk.text.startswith("Returns and Refunds: Opened electronics\n")
    assert "restocking fee" in chunk.text


def test_shipped_policy_corpus_is_chunked_without_empty_sections() -> None:
    """REQ-21: every shipped policy section produces a non-empty chunk."""
    chunks = load_policy_chunks(Path("data/policies"))

    assert len({chunk.source for chunk in chunks}) == 10
    assert all(len(chunk.text.split()) > 15 for chunk in chunks)
