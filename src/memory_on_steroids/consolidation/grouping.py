from abc import ABC, abstractmethod

from memory_on_steroids.consolidation.models import GroupingResult
from memory_on_steroids.models import Memory


class MemoryGrouper(ABC):
    """Abstract interface for grouping semantically related memories."""

    @abstractmethod
    def group(
        self,
        memories: list[Memory],
    ) -> GroupingResult:
        """Group related memories and identically ungrouped memories."""
        raise NotImplementedError
    