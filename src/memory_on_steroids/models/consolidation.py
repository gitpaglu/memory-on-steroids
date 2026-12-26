import math
from dataclasses import dataclass


@dataclass
class ConsolidationResult:
    """Represents the output of a memory consolidation operation."""

    content: str
    source_memory_ids: list[str]
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.content,str):
            raise TypeError("content must be a string")

        if not self.content.strip():
            raise ValueError("Content cannot be empty")

        if not isinstance(self.source_memory_ids,list):
            raise TypeError("source_memory_ids must be a list")

        if any(
            not isinstance(memory_id, str) or not memory_id.strip() for memory_id in self.source_memory_ids
        ):
            raise ValueError("source_memory_ids must contain non-empty strings")

        if len(self.source_memory_ids)!=len(set(self.source_memory_ids)):
            raise ValueError("source_memory_ids cannot contain duplicates")

        if isinstance(self.confidence, bool) or not isinstance(
            self.confidence, (int,float)
        ):
            raise TypeError("confidence must be a number")

        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <=1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")