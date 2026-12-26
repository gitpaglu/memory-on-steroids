from dataclasses import dataclass


@dataclass
class GroupingResult:
    """Represents the output of semantic memory grouping."""

    groups: list[list[str]]
    ungrouped_memory_ids: list[str]

    def __post_init__(self)->None:
        if not isinstance(self.groups,list):
            raise TypeError("groups must be a list")

        if not isinstance(self.ungrouped_memory_ids, list):
            raise TypeError("ungrouped_memory_ids must be a list")

        all_ids: list[str] = []

        for group in self.groups:
            if not isinstance(group, list):
                raise TypeError("each group must be a list")

            if not group:
                raise ValueError("group cannot contain empty groups")

            for memory_id in group:
                if not isinstance(memory_id, str):
                    raise TypeError("memory IDs must be strings")

                if not memory_id.strip():
                    raise ValueError("memory IDs cannot be empty")

                all_ids.append(memory_id)

        for memory_id in self.ungrouped_memory_ids:
            if not isinstance(memory_id, str):
                raise TypeError("ungrouped memory IDs must be strings")

            if not memory_id.strip():
                raise ValueError("ungrouped memory IDs cannot be empty")

            all_ids.append(memory_id)

        if len(all_ids) != len(set(all_ids)):
            raise ValueError(
                "memory IDs cannot appear more than once"
            )