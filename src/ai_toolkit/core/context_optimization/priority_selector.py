"""
Priority Selection System

Intelligent selection of most relevant information for context windows.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
import numpy as np
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from loguru import logger

@dataclass
class PriorityItem:
    """Item with priority score for selection."""
    content: str
    priority_score: float
    relevance_score: float
    recency_score: float
    importance_score: float
    metadata: Dict[str, Any]

class PrioritySelector(BaseModel):
    """Priority-based selection system for context optimization."""
    
    name: str = "PrioritySelector"
    model_name: str = "all-MiniLM-L6-v2"
    max_selected_items: int = 10
    relevance_weight: float = 0.4
    recency_weight: float = 0.3
    importance_weight: float = 0.3
    embedding_model: Optional[SentenceTransformer] = None
    selection_history: List[Any] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(self.model_name)
    
    def select_priority_items(self, items: List[Dict[str, Any]], query: str,
                            context: Optional[str] = None) -> List[PriorityItem]:
        """Select items based on priority scores."""
        priority_items = []
        
        for item in items:
            # Calculate individual scores
            relevance_score = self._calculate_relevance_score(item, query, context)
            recency_score = self._calculate_recency_score(item)
            importance_score = self._calculate_importance_score(item)
            
            # Calculate overall priority score
            priority_score = (
                relevance_score * self.relevance_weight +
                recency_score * self.recency_weight +
                importance_score * self.importance_weight
            )
            
            priority_item = PriorityItem(
                content=item.get("content", ""),
                priority_score=priority_score,
                relevance_score=relevance_score,
                recency_score=recency_score,
                importance_score=importance_score,
                metadata=item.get("metadata", {})
            )
            
            priority_items.append(priority_item)
        
        # Sort by priority score
        priority_items.sort(key=lambda x: x.priority_score, reverse=True)
        
        # Select top items
        selected_items = priority_items[:self.max_selected_items]
        
        self.selection_history.append({
            "query": query,
            "total_items": len(items),
            "selected_items": len(selected_items),
            "timestamp": datetime.now()
        })
        
        return selected_items
    
    def _calculate_relevance_score(self, item: Dict[str, Any], query: str, 
                                 context: Optional[str] = None) -> float:
        """Calculate relevance score for an item."""
        content = item.get("content", "")
        
        if not content:
            return 0.0
        
        # Generate embeddings
        query_text = query
        if context:
            query_text = f"{context} {query}"
        
        try:
            query_embedding = self.embedding_model.encode([query_text])[0]
            content_embedding = self.embedding_model.encode([content])[0]
            
            # Calculate cosine similarity
            similarity = np.dot(query_embedding, content_embedding)
            
            return max(0.0, min(1.0, similarity))
            
        except Exception as e:
            logger.warning(f"Failed to calculate relevance score: {e}")
            return 0.5  # Default score
    
    def _calculate_recency_score(self, item: Dict[str, Any]) -> float:
        """Calculate recency score for an item."""
        # Check for timestamp in metadata
        timestamp = item.get("metadata", {}).get("timestamp")
        if timestamp:
            try:
                if isinstance(timestamp, str):
                    from datetime import datetime
                    item_time = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                else:
                    item_time = timestamp
                
                current_time = datetime.now()
                time_diff = (current_time - item_time).total_seconds()
                
                # Exponential decay based on time difference
                # Items older than 30 days get very low scores
                decay_factor = np.exp(-time_diff / (30 * 24 * 3600))
                
                return max(0.0, min(1.0, decay_factor))
                
            except Exception as e:
                logger.warning(f"Failed to calculate recency score: {e}")
        
        return 0.5  # Default score for items without timestamp
    
    def _calculate_importance_score(self, item: Dict[str, Any]) -> float:
        """Calculate importance score for an item."""
        content = item.get("content", "")
        metadata = item.get("metadata", {})
        
        importance_score = 0.5  # Base score
        
        # Check for importance indicators in metadata
        if "importance" in metadata:
            importance_score = metadata["importance"]
        
        # Check for source reliability
        if "source_reliability" in metadata:
            importance_score = (importance_score + metadata["source_reliability"]) / 2
        
        # Check for content length (longer content might be more important)
        if len(content) > 100:
            importance_score += 0.1
        
        # Check for factual indicators
        factual_indicators = ["according to", "research shows", "studies indicate", "data shows"]
        for indicator in factual_indicators:
            if indicator in content.lower():
                importance_score += 0.1
        
        return max(0.0, min(1.0, importance_score))
    
    def get_selection_stats(self) -> Dict[str, Any]:
        """Get statistics about selection performance."""
        if not self.selection_history:
            return {"total_selections": 0}
        
        total_selections = len(self.selection_history)
        avg_selection_ratio = sum(s["selected_items"] / s["total_items"] 
                                for s in self.selection_history) / total_selections
        
        return {
            "total_selections": total_selections,
            "average_selection_ratio": avg_selection_ratio
        } 