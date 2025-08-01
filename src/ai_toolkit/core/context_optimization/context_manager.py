"""
Context Manager

Comprehensive context window management system that orchestrates all optimization components.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
from pydantic import BaseModel, Field
from loguru import logger
import numpy as np

from .dynamic_chunker import DynamicChunker
from .semantic_retriever import SemanticRetriever
from .memory_compressor import MemoryCompressor
from .priority_selector import PrioritySelector

@dataclass
class ContextWindow:
    """Represents an optimized context window."""
    content: str
    token_count: int
    optimization_ratio: float
    relevance_score: float
    compression_method: str
    metadata: Dict[str, Any]

class ContextManager(BaseModel):
    """Comprehensive context window management system."""
    
    name: str = "ContextManager"
    max_context_size: int = 4000
    target_compression_ratio: float = 0.6
    chunker: Optional[DynamicChunker] = None
    retriever: Optional[SemanticRetriever] = None
    compressor: Optional[MemoryCompressor] = None
    selector: Optional[PrioritySelector] = None
    context_history: List[Any] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.chunker is None:
            self.chunker = DynamicChunker()
        if self.retriever is None:
            self.retriever = SemanticRetriever()
        if self.compressor is None:
            self.compressor = MemoryCompressor()
        if self.selector is None:
            self.selector = PrioritySelector()
    
    async def optimize_context(self, content: str, query: str, 
                             target_size: Optional[int] = None) -> ContextWindow:
        """Optimize context window for given content and query."""
        target_size = target_size or self.max_context_size
        
        # Step 1: Chunk the content
        chunks = self.chunker.chunk_text(content, strategy="semantic")
        
        # Step 2: Add chunks to retriever
        for i, chunk in enumerate(chunks):
            self.retriever.add_document(
                doc_id=f"chunk_{i}",
                content=chunk.text,
                metadata=chunk.metadata
            )
        
        # Step 3: Retrieve relevant chunks
        retrieval_result = await self.retriever.retrieve(query, context=None)
        
        # Step 4: Convert retrieval results to items for priority selection
        items = []
        for result in retrieval_result.results:
            items.append({
                "content": result["content"],
                "metadata": result["metadata"]
            })
        
        # Step 5: Select priority items
        priority_items = self.selector.select_priority_items(items, query)
        
        # Step 6: Compress selected content
        selected_content = " ".join([item.content for item in priority_items])
        compressed_memory = self.compressor.compress_memory(selected_content, target_size)
        
        # Step 7: Create optimized context window
        optimization_ratio = 1 - (len(compressed_memory.compressed_content.split()) / len(content.split()))
        
        context_window = ContextWindow(
            content=compressed_memory.compressed_content,
            token_count=len(compressed_memory.compressed_content.split()),
            optimization_ratio=optimization_ratio,
            relevance_score=np.mean([item.relevance_score for item in priority_items]),
            compression_method="semantic_priority",
            metadata={
                "original_size": len(content.split()),
                "compressed_size": compressed_memory.compressed_size,
                "semantic_score": compressed_memory.semantic_score,
                "key_concepts": compressed_memory.key_concepts,
                "timestamp": datetime.now().isoformat()
            }
        )
        
        self.context_history.append(context_window)
        return context_window
    
    def get_context_stats(self) -> Dict[str, Any]:
        """Get statistics about context optimization performance."""
        if not self.context_history:
            return {"total_optimizations": 0}
        
        total_optimizations = len(self.context_history)
        avg_optimization_ratio = sum(c.optimization_ratio for c in self.context_history) / total_optimizations
        avg_relevance_score = sum(c.relevance_score for c in self.context_history) / total_optimizations
        
        return {
            "total_optimizations": total_optimizations,
            "average_optimization_ratio": avg_optimization_ratio,
            "average_relevance_score": avg_relevance_score,
            "chunker_stats": self.chunker.get_chunking_stats(),
            "retriever_stats": self.retriever.get_retrieval_stats(),
            "compressor_stats": self.compressor.get_compression_stats(),
            "selector_stats": self.selector.get_selection_stats()
        } 