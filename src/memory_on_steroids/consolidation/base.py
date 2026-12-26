from abc import ABC, abstractmethod

from memory_on_steroids.models import Memory
from memory_on_steroids.models.consolidation import ConsolidationResult


class ConsolidationProvider(ABC):
    """Abstract interface for memory consolidation providers."""

    @abstractmethod
    def consolidate(
        self,
        memories: list[Memory],
    ) -> ConsolidationResult:
        """Consolidate related memories into structured knowledge."""
        raise NotImplementedError