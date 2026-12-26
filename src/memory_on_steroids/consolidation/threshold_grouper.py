import math
from collections import defaultdict

from memory_on_steroids.consolidation.grouping import MemoryGrouper
from memory_on_steroids.consolidation.models import GroupingResult
from memory_on_steroids.consolidation.similarity import SimilarityProvider
from memory_on_steroids.models import Memory


class ThresholdMemoryGrouper(MemoryGrouper):
    """Groups memories using a similarity threshold and connected components."""

    def __init__(
            self,
            similarity_provider: SimilarityProvider,
            threshold: float = 0.8,
    ) -> None:
        if not isinstance(similarity_provider, SimilarityProvider):
            raise TypeError("similarity_provider must implement SimilarityProvider")
        
        if isinstance(threshold,bool) or not isinstance(threshold,(int,float)):
            raise TypeError("threshold must be a number")

        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")

        self.similarity_provider = similarity_provider
        self.threshold = float(threshold)

    def group(self, memories: list[Memory]) -> GroupingResult:
        if not isinstance(memories,list):
            raise TypeError("memories must be a list")

        if any(not isinstance(memory, Memory) for memory in memories):
            raise TypeError("all items must be Memory instances")

        if len({memory.id for memory in memories}) != len (memories):
            raise ValueError("memory IDs must be unique")

        adjacency: dict[str,set[str]] = defaultdict(set)

        for index, memory_a in enumerate(memories):
            for memory_b in memories[index+1:]:
                score = self.similarity_provider.similarity(
                    memory_a,
                    memory_b
                )

                if isinstance(score,bool) or not isinstance(score,(int,float)):
                    raise TypeError("similarity score must be a number")

                if not 0.0 <= score <= 1.0:
                    raise ValueError("similarity score must be between 0.0 and 1.0")

                if score >= self.threshold:
                    adjacency[memory_a.id].add(memory_b.id)
                    adjacency[memory_b.id].add(memory_a.id)

        visited: set[str] = set()
        groups: list[list[str]] = []
        ungrouped: list[str]=[]

        for memory in memories:
            memory_id = memory.id

            if memory_id in visited:
                continue

            if not adjacency[memory_id]:
                visited.add(memory_id)
                ungrouped.append(memory_id)
                continue

            component: list[str]=[]
            stack = [memory_id]

            while stack:
                current_id = stack.pop()

                if current_id in visited:
                    continue

                visited.add(current_id)
                component.append(current_id)

                for neighbour in sorted(adjacency[current_id], reverse=True):
                    if neighbour not in visited:
                        stack.append(neighbour)

            groups.append(component)

        return GroupingResult(
            groups=groups,
            ungrouped_memory_ids = ungrouped,
        )