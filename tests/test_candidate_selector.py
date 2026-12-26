from datetime import UTC, datetime, timedelta

import pytest

from memory_on_steroids.consolidation import CandidateSelector
from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage import InMemoryStore
from memory_on_steroids.types import MemoryType


@pytest.fixture
def store():
    memory_store = InMemoryStore()

    memories = [
        Memory(
            id="episodic-1",
            content="User prefers Python.",
            memory_type=MemoryType.EPISODIC,
            metadata={"topic": "programming"},
        ),
        Memory(
            id="episodic-2",
            content="User uses FastAPI.",
            memory_type=MemoryType.EPISODIC,
            metadata={"topic": "programming"},
        ),
        Memory(
            id="episodic-3",
            content="User likes science fiction.",
            memory_type=MemoryType.EPISODIC,
            metadata={"topic": "movies"},
        ),
        Memory(
            id="semantic-1",
            content="User prefers Python for backend development.",
            memory_type=MemoryType.SEMANTIC,
        ),
        Memory(
            id="working-1",
            content="Temporary task information.",
            memory_type=MemoryType.WORKING,
        ),
    ]

    for memory in memories:
        memory_store.add(memory)

    return memory_store


def test_select_returns_only_episodic_memories(store):
    selector = CandidateSelector(store)

    candidates = selector.select()

    assert len(candidates) == 3
    assert all(
        memory.memory_type == MemoryType.EPISODIC
        for memory in candidates
    )


def test_select_with_explicit_episodic_query(store):
    selector = CandidateSelector(store)

    query = MemoryQuery(memory_type=MemoryType.EPISODIC)

    candidates = selector.select(query)

    assert len(candidates) == 3


def test_select_rejects_non_episodic_query(store):
    selector = CandidateSelector(store)

    query = MemoryQuery(memory_type=MemoryType.SEMANTIC)

    with pytest.raises(ValueError, match="only supports episodic"):
        selector.select(query)


def test_select_filters_by_metadata(store):
    selector = CandidateSelector(store)

    query = MemoryQuery(
        metadata={"topic": "programming"},
    )

    candidates = selector.select(query)

    assert len(candidates) == 2
    assert {memory.id for memory in candidates} == {
        "episodic-1",
        "episodic-2",
    }


def test_select_filters_by_created_after(store):
    selector = CandidateSelector(store)

    now = datetime.now(UTC)

    old_memory = Memory(
        id="old-memory",
        content="Old episodic memory.",
        memory_type=MemoryType.EPISODIC,
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
    )

    store.add(old_memory)

    query = MemoryQuery(
        created_after=now - timedelta(days=5),
    )

    candidates = selector.select(query)

    assert "old-memory" not in {
        memory.id for memory in candidates
    }


def test_select_respects_limit(store):
    selector = CandidateSelector(store)

    query = MemoryQuery(limit=2)

    candidates = selector.select(query)

    assert len(candidates) == 2


def test_select_respects_offset(store):
    selector = CandidateSelector(store)

    query = MemoryQuery(offset=1)

    candidates = selector.select(query)

    assert len(candidates) == 2
    assert candidates[0].id == "episodic-2"


def test_select_respects_offset_and_limit(store):
    selector = CandidateSelector(store)

    query = MemoryQuery(offset=1, limit=1)

    candidates = selector.select(query)

    assert len(candidates) == 1
    assert candidates[0].id == "episodic-2"


def test_select_returns_empty_list_for_empty_store():
    selector = CandidateSelector(InMemoryStore())

    candidates = selector.select()

    assert candidates == []
