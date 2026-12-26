import pytest

from memory_on_steroids.consolidation import ThresholdMemoryGrouper
from memory_on_steroids.consolidation.similarity import SimilarityProvider
from memory_on_steroids.models import Memory
from memory_on_steroids.types import MemoryType


class MockSimilarityProvider(SimilarityProvider):
    """Returns predefined similarity scores for memory pairs."""

    def __init__(self, scores: dict[tuple[str, str], float]) -> None:
        self.scores = scores

    def similarity(self, memory_a: Memory, memory_b: Memory) -> float:
        key = (memory_a.id, memory_b.id)
        reverse_key = (memory_b.id, memory_a.id)

        if key in self.scores:
            return self.scores[key]

        if reverse_key in self.scores:
            return self.scores[reverse_key]

        return 0.0


def create_memory(memory_id: str) -> Memory:
    return Memory(
        id=memory_id,
        content=f"Memory content {memory_id}",
        memory_type=MemoryType.EPISODIC,
    )


def test_groups_memories_above_threshold():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): 0.9,
    })

    grouper = ThresholdMemoryGrouper(provider, threshold=0.8)

    result = grouper.group(memories)

    assert result.groups == [["memory-1", "memory-2"]]
    assert result.ungrouped_memory_ids == []


def test_memories_below_threshold_remain_ungrouped():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): 0.5,
    })

    grouper = ThresholdMemoryGrouper(provider, threshold=0.8)

    result = grouper.group(memories)

    assert result.groups == []
    assert result.ungrouped_memory_ids == ["memory-1", "memory-2"]


def test_groups_memories_at_exact_threshold():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): 0.8,
    })

    grouper = ThresholdMemoryGrouper(provider, threshold=0.8)

    result = grouper.group(memories)

    assert result.groups == [["memory-1", "memory-2"]]


def test_supports_transitive_grouping():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
        create_memory("memory-3"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): 0.9,
        ("memory-2", "memory-3"): 0.85,
        ("memory-1", "memory-3"): 0.4,
    })

    grouper = ThresholdMemoryGrouper(provider, threshold=0.8)

    result = grouper.group(memories)

    assert result.groups == [
        ["memory-1", "memory-2", "memory-3"]
    ]
    assert result.ungrouped_memory_ids == []


def test_identifies_multiple_independent_groups():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
        create_memory("memory-3"),
        create_memory("memory-4"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): 0.9,
        ("memory-3", "memory-4"): 0.95,
    })

    grouper = ThresholdMemoryGrouper(provider, threshold=0.8)

    result = grouper.group(memories)

    assert result.groups == [
        ["memory-1", "memory-2"],
        ["memory-3", "memory-4"],
    ]
    assert result.ungrouped_memory_ids == []


def test_identifies_groups_and_ungrouped_memories():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
        create_memory("memory-3"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): 0.9,
    })

    grouper = ThresholdMemoryGrouper(provider, threshold=0.8)

    result = grouper.group(memories)

    assert result.groups == [["memory-1", "memory-2"]]
    assert result.ungrouped_memory_ids == ["memory-3"]


def test_empty_input_returns_empty_result():
    provider = MockSimilarityProvider({})
    grouper = ThresholdMemoryGrouper(provider)

    result = grouper.group([])

    assert result.groups == []
    assert result.ungrouped_memory_ids == []


def test_rejects_non_list_memories():
    provider = MockSimilarityProvider({})
    grouper = ThresholdMemoryGrouper(provider)

    with pytest.raises(TypeError, match="memories must be a list"):
        grouper.group("not a list")


def test_rejects_non_memory_items():
    provider = MockSimilarityProvider({})
    grouper = ThresholdMemoryGrouper(provider)

    with pytest.raises(TypeError, match="all items must be Memory instances"):
        grouper.group(["not a memory"])


def test_rejects_duplicate_memory_ids():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-1"),
    ]

    provider = MockSimilarityProvider({})
    grouper = ThresholdMemoryGrouper(provider)

    with pytest.raises(ValueError, match="memory IDs must be unique"):
        grouper.group(memories)


@pytest.mark.parametrize(
    "score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.1,
        1.1,
    ],
)
def test_rejects_invalid_similarity_scores(score):
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): score,
    })

    grouper = ThresholdMemoryGrouper(provider)

    with pytest.raises(ValueError, match="similarity score"):
        grouper.group(memories)


def test_rejects_non_numeric_similarity_score():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): "high",
    })

    grouper = ThresholdMemoryGrouper(provider)

    with pytest.raises(TypeError, match="similarity score must be a number"):
        grouper.group(memories)


@pytest.mark.parametrize(
    "threshold",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_rejects_invalid_threshold(threshold):
    provider = MockSimilarityProvider({})

    with pytest.raises(ValueError, match="threshold"):
        ThresholdMemoryGrouper(provider, threshold=threshold)


def test_rejects_non_numeric_threshold():
    provider = MockSimilarityProvider({})

    with pytest.raises(TypeError, match="threshold must be a number"):
        ThresholdMemoryGrouper(provider, threshold="high")


def test_rejects_boolean_threshold():
    provider = MockSimilarityProvider({})

    with pytest.raises(TypeError, match="threshold must be a number"):
        ThresholdMemoryGrouper(provider, threshold=True)


def test_rejects_boolean_similarity_score():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): True,
    })

    grouper = ThresholdMemoryGrouper(provider)

    with pytest.raises(TypeError, match="similarity score must be a number"):
        grouper.group(memories)


def test_every_memory_id_appears_exactly_once():
    memories = [
        create_memory("memory-1"),
        create_memory("memory-2"),
        create_memory("memory-3"),
        create_memory("memory-4"),
        create_memory("memory-5"),
    ]

    provider = MockSimilarityProvider({
        ("memory-1", "memory-2"): 0.9,
        ("memory-2", "memory-3"): 0.85,
        ("memory-4", "memory-5"): 0.95,
    })

    grouper = ThresholdMemoryGrouper(provider)

    result = grouper.group(memories)

    output_ids = [
        memory_id
        for group in result.groups
        for memory_id in group
    ] + result.ungrouped_memory_ids

    assert sorted(output_ids) == sorted(memory.id for memory in memories)
    assert len(output_ids) == len(set(output_ids))
