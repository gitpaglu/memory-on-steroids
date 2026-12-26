from abc import ABC, abstractmethod

from memory_on_steroids.models import Memory


class SimilarityProvider(ABC):
    """Abstract interface for measuring semantic similarity between memories."""

    @abstractmethod
    def similarity(
        self,
        memory_a: Memory,
        memory_b: Memory
    ) -> float:
        """Return a similarity score between two memories in the range [0,1]."""

        raise NotImplementedError