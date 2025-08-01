"""
Memory Management System

Persistent state and knowledge retention for agentic systems.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import json
import pickle
from pydantic import BaseModel, Field
from loguru import logger

@dataclass
class MemoryItem:
    """Represents a memory item."""
    id: str
    content: str
    memory_type: str  # 'fact', 'experience', 'knowledge', 'task'
    importance: float
    created_at: datetime
    accessed_at: datetime
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class MemoryQuery:
    """Query for memory retrieval."""
    query: str
    memory_types: Optional[List[str]] = None
    min_importance: float = 0.0
    max_results: int = 10

class MemoryManager(BaseModel):
    """Memory management system for persistent agent state."""
    
    name: str = "MemoryManager"
    max_memory_size: int = 10000
    memory_decay_rate: float = 0.1
    memories: Dict[str, Any] = Field(default_factory=dict)
    memory_index: Dict[str, List[str]] = Field(default_factory=dict)
    access_history: List[Any] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if not self.memories:
            self.memories = {}
        if not self.memory_index:
            self.memory_index = {}
        if not self.access_history:
            self.access_history = []
    
    def store_memory(self, content: str, memory_type: str, importance: float = 0.5,
                    metadata: Optional[Dict[str, Any]] = None) -> str:
        """Store a new memory item."""
        import uuid
        
        memory_id = str(uuid.uuid4())
        now = datetime.now()
        
        memory_item = MemoryItem(
            id=memory_id,
            content=content,
            memory_type=memory_type,
            importance=importance,
            created_at=now,
            accessed_at=now,
            metadata=metadata or {}
        )
        
        self.memories[memory_id] = memory_item
        
        # Update index
        if memory_type not in self.memory_index:
            self.memory_index[memory_type] = []
        self.memory_index[memory_type].append(memory_id)
        
        # Cleanup if memory is full
        if len(self.memories) > self.max_memory_size:
            self._cleanup_old_memories()
        
        logger.info(f"Stored memory: {memory_id} ({memory_type})")
        return memory_id
    
    def retrieve_memories(self, query: MemoryQuery) -> List[MemoryItem]:
        """Retrieve memories based on query."""
        candidates = []
        
        # Filter by memory type
        if query.memory_types:
            for memory_type in query.memory_types:
                if memory_type in self.memory_index:
                    for memory_id in self.memory_index[memory_type]:
                        memory = self.memories.get(memory_id)
                        if memory and memory.importance >= query.min_importance:
                            candidates.append(memory)
        else:
            # Include all memory types
            for memory in self.memories.values():
                if memory.importance >= query.min_importance:
                    candidates.append(memory)
        
        # Score candidates based on query relevance
        scored_candidates = []
        for memory in candidates:
            relevance_score = self._calculate_relevance_score(memory, query.query)
            recency_score = self._calculate_recency_score(memory)
            
            # Combined score
            combined_score = (relevance_score * 0.7 + recency_score * 0.3) * memory.importance
            
            scored_candidates.append((memory, combined_score))
        
        # Sort by score and return top results
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        results = [memory for memory, score in scored_candidates[:query.max_results]]
        
        # Update access times
        for memory in results:
            memory.accessed_at = datetime.now()
            memory.access_count += 1
        
        return results
    
    def _calculate_relevance_score(self, memory: MemoryItem, query: str) -> float:
        """Calculate relevance score between memory and query."""
        # Simple keyword matching - in production, use semantic similarity
        query_words = set(query.lower().split())
        memory_words = set(memory.content.lower().split())
        
        if not query_words:
            return 0.5
        
        overlap = len(query_words.intersection(memory_words))
        relevance = overlap / len(query_words)
        
        return min(1.0, relevance)
    
    def _calculate_recency_score(self, memory: MemoryItem) -> float:
        """Calculate recency score for memory."""
        now = datetime.now()
        time_diff = (now - memory.accessed_at).total_seconds()
        
        # Exponential decay
        decay_factor = 1.0 / (1.0 + time_diff / (24 * 3600))  # 24-hour half-life
        
        return max(0.0, min(1.0, decay_factor))
    
    def update_memory(self, memory_id: str, content: Optional[str] = None,
                     importance: Optional[float] = None,
                     metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Update an existing memory item."""
        if memory_id not in self.memories:
            return False
        
        memory = self.memories[memory_id]
        
        if content is not None:
            memory.content = content
        
        if importance is not None:
            memory.importance = importance
        
        if metadata is not None:
            memory.metadata.update(metadata)
        
        memory.accessed_at = datetime.now()
        
        logger.info(f"Updated memory: {memory_id}")
        return True
    
    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory item."""
        if memory_id not in self.memories:
            return False
        
        memory = self.memories[memory_id]
        
        # Remove from index
        if memory.memory_type in self.memory_index:
            self.memory_index[memory.memory_type].remove(memory_id)
        
        # Remove from memories
        del self.memories[memory_id]
        
        logger.info(f"Deleted memory: {memory_id}")
        return True
    
    def _cleanup_old_memories(self):
        """Clean up old and less important memories."""
        # Calculate memory scores
        memory_scores = []
        for memory in self.memories.values():
            recency_score = self._calculate_recency_score(memory)
            combined_score = recency_score * memory.importance
            
            memory_scores.append((memory.id, combined_score))
        
        # Sort by score (lowest first)
        memory_scores.sort(key=lambda x: x[1])
        
        # Remove bottom 10%
        num_to_remove = len(self.memories) // 10
        for memory_id, _ in memory_scores[:num_to_remove]:
            self.delete_memory(memory_id)
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about memory usage."""
        total_memories = len(self.memories)
        
        # Memory type distribution
        type_distribution = {}
        for memory in self.memories.values():
            memory_type = memory.memory_type
            type_distribution[memory_type] = type_distribution.get(memory_type, 0) + 1
        
        # Average importance
        avg_importance = sum(m.importance for m in self.memories.values()) / max(total_memories, 1)
        
        # Most accessed memories
        most_accessed = sorted(
            self.memories.values(),
            key=lambda m: m.access_count,
            reverse=True
        )[:5]
        
        return {
            "total_memories": total_memories,
            "memory_types": type_distribution,
            "average_importance": avg_importance,
            "most_accessed": [
                {
                    "id": m.id,
                    "content": m.content[:100] + "...",
                    "access_count": m.access_count
                }
                for m in most_accessed
            ]
        }
    
    def export_memories(self, filepath: str) -> bool:
        """Export memories to file."""
        try:
            export_data = {
                "memories": {k: v.__dict__ for k, v in self.memories.items()},
                "memory_index": self.memory_index,
                "export_timestamp": datetime.now().isoformat()
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(export_data, f)
            
            logger.info(f"Exported memories to: {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export memories: {e}")
            return False
    
    def import_memories(self, filepath: str) -> bool:
        """Import memories from file."""
        try:
            with open(filepath, 'rb') as f:
                import_data = pickle.load(f)
            
            # Clear existing memories
            self.memories.clear()
            self.memory_index.clear()
            
            # Import memories
            for memory_id, memory_dict in import_data["memories"].items():
                # Convert datetime strings back to datetime objects
                memory_dict["created_at"] = datetime.fromisoformat(memory_dict["created_at"])
                memory_dict["accessed_at"] = datetime.fromisoformat(memory_dict["accessed_at"])
                
                memory_item = MemoryItem(**memory_dict)
                self.memories[memory_id] = memory_item
            
            # Import index
            self.memory_index = import_data["memory_index"]
            
            logger.info(f"Imported memories from: {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to import memories: {e}")
            return False 