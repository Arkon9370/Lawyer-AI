from core.config import load_config
from core.pipeline import AILawyerPipeline
from core.schemas import Chunk, SourceType
from ingest import index_path, load_index, save_index
from memory.case_memory import ConversationMemory
from rag.hybrid import HybridIndex


def test_local_source_search_uses_only_the_current_sessions_documents(tmp_path):
    config = tmp_path / "local.yaml"
    config.write_text("index_dir: state/indexes\nconversations_dir: state/conversations\n")
    cfg = load_config(str(config))
    assert cfg.index_dir == tmp_path / "state/indexes"

    legal = HybridIndex("legal_global", None)
    first = HybridIndex("first", None)
    second = HybridIndex("second", None)
    first.add([
        Chunk(
            chunk_id="lease-1",
            document_id="lease.txt",
            source_type=SourceType.USER_DOCUMENT,
            text="The security deposit is refundable within thirty calendar days.",
        )
    ])
    indexes = {"first": first, "second": second}
    pipeline = AILawyerPipeline(cfg, None, legal, indexes.__getitem__)

    question = "What does my document say about the security deposit?"
    result = pipeline.answer("first", question, ConversationMemory("first", cfg.conversations_dir))
    assert "thirty calendar days" in result.answer
    assert [chunk.document_id for chunk in result.sources] == ["lease.txt"]

    result = pipeline.answer("second", question, ConversationMemory("second", cfg.conversations_dir))
    assert result.abstained and not result.sources


def test_local_legal_index_round_trip_and_reingestion(tmp_path):
    chunk = Chunk(
        chunk_id="example::12",
        document_id="example",
        title="Example Act",
        section="12",
        text="An example passage for testing.",
        source_type=SourceType.LEGAL,
    )
    index = HybridIndex("legal_global", None)
    index.add([chunk])
    path = index_path(tmp_path, "legal_global")
    save_index(index, path)
    loaded = load_index(path)
    assert loaded is not None
    loaded.add([chunk])
    assert len(loaded.chunks) == 1
    assert loaded.search("Section 12, Example Act", 5, 5)[0][0][0] == 0
    assert loaded.search("unrelated words", 5, 5) == ([], [])
