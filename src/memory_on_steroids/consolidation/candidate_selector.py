from memory_on_steroids.models import Memory, MemoryQuery
from memory_on_steroids.storage import MemoryStore
from memory_on_steroids.types import MemoryType


class CandidateSelector:
    """Selects episodic memories eligible for consolidation."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def select(
        self,
        query: MemoryQuery | None = None,
         ) -> list[Memory]:
        """Select episodic memories matching the supplied criteria."""

        if query is None:
            query = MemoryQuery(memory_type=MemoryType.EPISODIC)

        elif query.memory_type not in (None, MemoryType.EPISODIC):
            raise ValueError(
                "CandidateSelector only supports episodic memories."
            )

        episodic_query = MemoryQuery(
            query=query.query,
            memory_type=MemoryType.EPISODIC,
            source=query.source,
            metadata=query.metadata,
            created_after=query.created_after,
            created_before=query.created_before,
        )

        candidates = self.store.search(episodic_query)

        return candidates[query.offset:] if query.limit is None else candidates[
            query.offset : query.offset + query.limit
        ]