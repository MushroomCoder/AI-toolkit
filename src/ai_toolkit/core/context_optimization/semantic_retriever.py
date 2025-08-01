"""
Semantic Retrieval System

Context-aware information retrieval using semantic similarity.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
import numpy as np
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from loguru import logger

@dataclass
class RetrievalResult:
    """Result of semantic retrieval."""
    query: str
    results: List[Dict[str, Any]]
    similarity_scores: List[float]
    total_results: int
    retrieval_time: float
    metadata: Dict[str, Any]

class SemanticRetriever(BaseModel):
    """Context-aware semantic retrieval system."""
    
    name: str = "SemanticRetriever"
    model_name: str = "all-MiniLM-L6-v2"
    max_results: int = 10
    similarity_threshold: float = 0.5
    embedding_model: Optional[SentenceTransformer] = None
    document_store: Dict[str, Any] = Field(default_factory=dict)
    retrieval_history: List[Any] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(self.model_name)
    
    def add_document(self, doc_id: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add a document to the retrieval system."""
        # Generate embedding for the document
        embedding = self.embedding_model.encode([content])[0]
        
        self.document_store[doc_id] = {
            "content": content,
            "embedding": embedding,
            "metadata": metadata or {},
            "added_at": datetime.now()
        }
        
        logger.info(f"Added document {doc_id} to retrieval system")
    
    def add_documents(self, documents: List[Tuple[str, str, Optional[Dict[str, Any]]]]) -> None:
        """Add multiple documents at once."""
        for doc_id, content, metadata in documents:
            self.add_document(doc_id, content, metadata)
    
    async def retrieve(self, query: str, context: Optional[str] = None,
                      filters: Optional[Dict[str, Any]] = None) -> RetrievalResult:
        """Retrieve semantically similar documents."""
        start_time = datetime.now()
        
        # Generate query embedding
        query_text = query
        if context:
            query_text = f"{context} {query}"
        
        query_embedding = self.embedding_model.encode([query_text])[0]
        
        # Calculate similarities
        similarities = []
        results = []
        
        for doc_id, doc_data in self.document_store.items():
            # Apply filters if specified
            if filters and not self._apply_filters(doc_data, filters):
                continue
            
            # Calculate similarity
            similarity = np.dot(query_embedding, doc_data["embedding"])
            
            if similarity >= self.similarity_threshold:
                similarities.append(similarity)
                results.append({
                    "doc_id": doc_id,
                    "content": doc_data["content"],
                    "metadata": doc_data["metadata"],
                    "similarity": float(similarity)
                })
        
        # Sort by similarity
        sorted_results = sorted(results, key=lambda x: x["similarity"], reverse=True)
        
        # Limit results
        limited_results = sorted_results[:self.max_results]
        limited_similarities = [r["similarity"] for r in limited_results]
        
        retrieval_time = (datetime.now() - start_time).total_seconds()
        
        result = RetrievalResult(
            query=query,
            results=limited_results,
            similarity_scores=limited_similarities,
            total_results=len(limited_results),
            retrieval_time=retrieval_time,
            metadata={
                "context_used": context is not None,
                "filters_applied": filters is not None,
                "total_documents": len(self.document_store)
            }
        )
        
        self.retrieval_history.append(result)
        return result
    
    def _apply_filters(self, doc_data: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Apply filters to document data."""
        metadata = doc_data["metadata"]
        
        for filter_key, filter_value in filters.items():
            if filter_key not in metadata:
                return False
            
            if isinstance(filter_value, (list, tuple)):
                if metadata[filter_key] not in filter_value:
                    return False
            else:
                if metadata[filter_key] != filter_value:
                    return False
        
        return True
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get statistics about retrieval performance."""
        if not self.retrieval_history:
            return {"total_queries": 0}
        
        total_queries = len(self.retrieval_history)
        avg_retrieval_time = sum(r.retrieval_time for r in self.retrieval_history) / total_queries
        avg_results = sum(r.total_results for r in self.retrieval_history) / total_queries
        
        return {
            "total_queries": total_queries,
            "average_retrieval_time": avg_retrieval_time,
            "average_results_per_query": avg_results,
            "total_documents": len(self.document_store)
        } 