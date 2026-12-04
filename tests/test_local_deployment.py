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


def test_combined_search_keeps_uploaded_act(tmp_path):
    cfg = load_config()
    uploads = HybridIndex("uploads", None)
    uploads.add([Chunk(chunk_id="rti-1", document_id="rti.txt", source_type=SourceType.USER_DOCUMENT,
                       text="Right to Information Act sample passage: the fixture token is turquoise.")])
    pipeline = AILawyerPipeline(cfg, None, HybridIndex("legal", None), lambda _: uploads)
    result = pipeline.answer("demo", "What is the fixture token in my uploaded Right to Information Act document?",
                             ConversationMemory("demo", tmp_path), use_legal=True)
    assert not result.abstained and result.sources[0].document_id == "rti.txt"


def test_invalid_model_id_reports_setting(tmp_path):
    import pytest

    config = tmp_path / "invalid.yaml"
    config.write_text("model:\n  base_model: 123\n")
    with pytest.raises(ValueError, match=r"model\.base_model"):
        load_config(str(config))
