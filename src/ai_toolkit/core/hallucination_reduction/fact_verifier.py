"""
Fact Verification System

Multi-source validation pipeline for detecting and correcting AI hallucinations.
"""

import asyncio
import json
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
import aiohttp
from loguru import logger
from pydantic import BaseModel, Field
import numpy as np
from sentence_transformers import SentenceTransformer

@dataclass
class VerificationResult:
    """Result of fact verification process."""
    claim: str
    is_verified: bool
    confidence_score: float
    supporting_sources: List[str]
    contradicting_sources: List[str]
    verification_time: float
    metadata: Dict[str, Any]

class FactVerifier(BaseModel):
    """Multi-source fact verification system."""
    
    name: str = "FactVerifier"
    model_name: str = "all-MiniLM-L6-v2"
    similarity_threshold: float = 0.7
    max_sources: int = 10
    timeout: int = 30
    embedding_model: Optional[SentenceTransformer] = None
    verified_facts_cache: Dict[str, Any] = Field(default_factory=dict)
    source_apis: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(self.model_name)
        if not self.source_apis:
            self.source_apis = self._initialize_source_apis()
    
    def _initialize_source_apis(self) -> Dict[str, Any]:
        """Initialize various fact-checking APIs and sources."""
        return {
            "wikipedia": "https://en.wikipedia.org/api/rest_v1/page/summary/",
            "factcheck": "https://www.factcheck.org/api/",
            "snopes": "https://www.snopes.com/api/",
            "reuters": "https://www.reuters.com/api/",
            "ap": "https://apnews.com/api/"
        }
    
    async def verify_claim(self, claim: str, context: Optional[str] = None) -> VerificationResult:
        """
        Verify a claim against multiple sources.
        
        Args:
            claim: The claim to verify
            context: Additional context for the claim
            
        Returns:
            VerificationResult with verification details
        """
        start_time = datetime.now()
        
        # Check cache first
        cache_key = f"{claim}:{context}"
        if cache_key in self.verified_facts_cache:
            return self.verified_facts_cache[cache_key]
        
        # Extract key entities and facts
        entities = await self._extract_entities(claim)
        
        # Search multiple sources
        search_results = await asyncio.gather(*[
            self._search_source(source_name, source_url, claim, entities)
            for source_name, source_url in self.source_apis.items()
        ])
        
        # Analyze results
        verification_data = await self._analyze_results(claim, search_results)
        
        # Calculate confidence score
        confidence_score = self._calculate_confidence(verification_data)
        
        # Determine verification status
        is_verified = confidence_score > 0.8
        
        result = VerificationResult(
            claim=claim,
            is_verified=is_verified,
            confidence_score=confidence_score,
            supporting_sources=verification_data["supporting"],
            contradicting_sources=verification_data["contradicting"],
            verification_time=(datetime.now() - start_time).total_seconds(),
            metadata=verification_data["metadata"]
        )
        
        # Cache result
        self.verified_facts_cache[cache_key] = result
        
        return result
    
    async def _extract_entities(self, claim: str) -> List[str]:
        """Extract key entities from the claim for targeted searching."""
        # Simple entity extraction - in production, use NER models
        import re
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', claim)
        return entities[:5]  # Limit to top 5 entities
    
    async def _search_source(self, source_name: str, source_url: str, 
                           claim: str, entities: List[str]) -> Dict[str, Any]:
        """Search a specific source for verification data."""
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
                # Construct search query
                search_query = self._construct_search_query(claim, entities)
                
                # Make API call (simplified - in production, implement proper API calls)
                response_data = await self._make_api_call(session, source_url, search_query)
                
                return {
                    "source": source_name,
                    "data": response_data,
                    "relevance_score": self._calculate_relevance(claim, response_data),
                    "timestamp": datetime.now().isoformat()
                }
                
        except Exception as e:
            logger.warning(f"Failed to search {source_name}: {e}")
            return {
                "source": source_name,
                "data": {},
                "relevance_score": 0.0,
                "error": str(e)
            }
    
    def _construct_search_query(self, claim: str, entities: List[str]) -> str:
        """Construct an optimized search query from claim and entities."""
        # Combine claim with key entities for better search results
        query_parts = [claim] + entities[:3]
        return " ".join(query_parts)
    
    async def _make_api_call(self, session: aiohttp.ClientSession, 
                            url: str, query: str) -> Dict[str, Any]:
        """Make API call to external source (simplified implementation)."""
        # This is a simplified implementation
        # In production, implement proper API authentication and rate limiting
        
        # Simulate API response for demo purposes
        await asyncio.sleep(0.1)  # Simulate network delay
        
        return {
            "title": f"Search result for: {query}",
            "content": f"Sample content related to {query}",
            "url": f"{url}?q={query}",
            "published_date": datetime.now().isoformat(),
            "reliability_score": np.random.uniform(0.7, 1.0)
        }
    
    def _calculate_relevance(self, claim: str, response_data: Dict[str, Any]) -> float:
        """Calculate relevance score between claim and response data."""
        if not response_data.get("content"):
            return 0.0
        
        # Use sentence embeddings for semantic similarity
        claim_embedding = self.embedding_model.encode([claim])
        content_embedding = self.embedding_model.encode([response_data["content"]])
        
        similarity = np.dot(claim_embedding, content_embedding.T)[0][0]
        return float(similarity)
    
    async def _analyze_results(self, claim: str, search_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze search results to determine verification status."""
        supporting_sources = []
        contradicting_sources = []
        metadata = {
            "total_sources": len(search_results),
            "high_relevance_sources": 0,
            "average_relevance": 0.0
        }
        
        total_relevance = 0.0
        high_relevance_count = 0
        
        for result in search_results:
            relevance = result.get("relevance_score", 0.0)
            total_relevance += relevance
            
            if relevance > self.similarity_threshold:
                high_relevance_count += 1
                supporting_sources.append(result["source"])
            elif relevance < 0.3:  # Low relevance might indicate contradiction
                contradicting_sources.append(result["source"])
        
        metadata["high_relevance_sources"] = high_relevance_count
        metadata["average_relevance"] = total_relevance / len(search_results) if search_results else 0.0
        
        return {
            "supporting": supporting_sources,
            "contradicting": contradicting_sources,
            "metadata": metadata
        }
    
    def _calculate_confidence(self, verification_data: Dict[str, Any]) -> float:
        """Calculate confidence score based on verification data."""
        supporting_count = len(verification_data["supporting"])
        contradicting_count = len(verification_data["contradicting"])
        total_sources = verification_data["metadata"]["total_sources"]
        avg_relevance = verification_data["metadata"]["average_relevance"]
        
        # Base confidence on supporting vs contradicting sources
        base_confidence = supporting_count / max(total_sources, 1)
        
        # Adjust for relevance
        relevance_factor = avg_relevance
        
        # Penalize contradictions
        contradiction_penalty = contradicting_count * 0.2
        
        confidence = (base_confidence * relevance_factor) - contradiction_penalty
        return max(0.0, min(1.0, confidence))
    
    async def batch_verify(self, claims: List[str]) -> List[VerificationResult]:
        """Verify multiple claims in parallel."""
        tasks = [self.verify_claim(claim) for claim in claims]
        return await asyncio.gather(*tasks)
    
    def get_verification_stats(self) -> Dict[str, Any]:
        """Get statistics about verification performance."""
        total_verified = len([r for r in self.verified_facts_cache.values() if r.is_verified])
        total_claims = len(self.verified_facts_cache)
        
        return {
            "total_claims_verified": total_claims,
            "verified_claims": total_verified,
            "verification_rate": total_verified / max(total_claims, 1),
            "average_confidence": np.mean([r.confidence_score for r in self.verified_facts_cache.values()]),
            "cache_size": len(self.verified_facts_cache)
        } 