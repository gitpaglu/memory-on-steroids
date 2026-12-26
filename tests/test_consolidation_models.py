
import pytest

from memory_on_steroids.consolidation import GroupingResult


def test_grouping_result_accepts_valid_groups():
    result = GroupingResult(
        groups=[
            ["memory-1", "memory-2"],
            ["memory-3", "memory-4"],
        ],
        ungrouped_memory_ids=["memory-5"],
    )

    assert len(result.groups) == 2
    assert result.ungrouped_memory_ids == ["memory-5"]


def test_grouping_result_accepts_all_ungrouped():
    result = GroupingResult(
        groups=[],
        ungrouped_memory_ids=["memory-1", "memory-2"],
    )

    assert result.groups == []
    assert len(result.ungrouped_memory_ids) == 2


def test_grouping_result_accepts_empty_result():
    result = GroupingResult(
        groups=[],
        ungrouped_memory_ids=[],
    )

    assert result.groups == []
    assert result.ungrouped_memory_ids == []


def test_grouping_result_rejects_non_list_groups():
    with pytest.raises(TypeError, match="groups must be a list"):
        GroupingResult(
            groups="memory-1",
            ungrouped_memory_ids=[],
        )


def test_grouping_result_rejects_non_list_ungrouped_ids():
    with pytest.raises(
        TypeError,
        match="ungrouped_memory_ids must be a list",
    ):
        GroupingResult(
            groups=[],
            ungrouped_memory_ids="memory-1",
        )


def test_grouping_result_rejects_non_list_group():
    with pytest.raises(TypeError, match="each group must be a list"):
        GroupingResult(
            groups=["memory-1"],
            ungrouped_memory_ids=[],
        )


def test_grouping_result_rejects_empty_group():
    with pytest.raises(ValueError, match="empty groups"):
        GroupingResult(
            groups=[[]],
            ungrouped_memory_ids=[],
        )


def test_grouping_result_rejects_non_string_memory_id():
    with pytest.raises(TypeError, match="memory IDs must be strings"):
        GroupingResult(
            groups=[[123]],
            ungrouped_memory_ids=[],
        )


def test_grouping_result_rejects_empty_memory_id():
    with pytest.raises(ValueError, match="memory IDs cannot be empty"):
        GroupingResult(
            groups=[["   "]],
            ungrouped_memory_ids=[],
        )


def test_grouping_result_rejects_duplicate_ids_within_group():
    with pytest.raises(ValueError, match="more than once"):
        GroupingResult(
            groups=[["memory-1", "memory-1"]],
            ungrouped_memory_ids=[],
        )


def test_grouping_result_rejects_duplicate_ids_across_groups():
    with pytest.raises(ValueError, match="more than once"):
        GroupingResult(
            groups=[
                ["memory-1", "memory-2"],
                ["memory-2", "memory-3"],
            ],
            ungrouped_memory_ids=[],
        )


def test_grouping_result_rejects_grouped_and_ungrouped_overlap():
    with pytest.raises(ValueError, match="more than once"):
        GroupingResult(
            groups=[["memory-1", "memory-2"]],
            ungrouped_memory_ids=["memory-2"],
        )


def test_grouping_result_rejects_duplicate_ungrouped_ids():
    with pytest.raises(ValueError, match="more than once"):
        GroupingResult(
            groups=[],
            ungrouped_memory_ids=["memory-1", "memory-1"],
        )


def test_grouping_result_rejects_non_string_ungrouped_id():
    with pytest.raises(
        TypeError,
        match="ungrouped memory IDs must be strings",
    ):
        GroupingResult(
            groups=[],
            ungrouped_memory_ids=[123],
        )


def test_grouping_result_rejects_empty_ungrouped_id():
    with pytest.raises(
        ValueError,
        match="ungrouped memory IDs cannot be empty",
    ):
        GroupingResult(
            groups=[],
            ungrouped_memory_ids=["   "],
        )
