"""
Source Attribution System

Track information provenance and provide source citations for AI responses.
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from pydantic import BaseModel, Field
from loguru import logger

@dataclass
class Source:
    """Represents a source of information."""
    url: str
    title: str
    author: Optional[str] = None
    publication_date: Optional[datetime] = None
    reliability_score: float = 0.5
    domain: Optional[str] = None
    content_type: str = "web"
    metadata: Dict[str, Any] = None

@dataclass
class Attribution:
    """Represents source attribution for a claim."""
    claim: str
    sources: List[Source]
    confidence_score: float
    attribution_type: str  # 'direct', 'inferred', 'multiple'
    created_at: datetime

class SourceAttributor(BaseModel):
    """Source attribution system for tracking information provenance."""
    
    name: str = "SourceAttributor"
    min_confidence_threshold: float = 0.6
    attribution_history: List[Any] = Field(default_factory=list)
    source_cache: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
    
    def attribute_claim(self, claim: str, sources: List[Dict[str, Any]]) -> Attribution:
        """Attribute a claim to its sources."""
        # Process sources
        processed_sources = []
        for source_data in sources:
            source = self._process_source(source_data)
            processed_sources.append(source)
        
        # Calculate confidence score
        confidence_score = self._calculate_attribution_confidence(claim, processed_sources)
        
        # Determine attribution type
        attribution_type = self._determine_attribution_type(processed_sources)
        
        attribution = Attribution(
            claim=claim,
            sources=processed_sources,
            confidence_score=confidence_score,
            attribution_type=attribution_type,
            created_at=datetime.now()
        )
        
        self.attribution_history.append(attribution)
        return attribution
    
    def _process_source(self, source_data: Dict[str, Any]) -> Source:
        """Process raw source data into Source object."""
        url = source_data.get("url", "")
        title = source_data.get("title", "")
        author = source_data.get("author")
        publication_date = source_data.get("publication_date")
        reliability_score = source_data.get("reliability_score", 0.5)
        domain = source_data.get("domain")
        content_type = source_data.get("content_type", "web")
        metadata = source_data.get("metadata", {})
        
        # Extract domain from URL if not provided
        if not domain and url:
            domain = self._extract_domain(url)
        
        return Source(
            url=url,
            title=title,
            author=author,
            publication_date=publication_date,
            reliability_score=reliability_score,
            domain=domain,
            content_type=content_type,
            metadata=metadata
        )
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        import re
        domain_pattern = r'https?://(?:www\.)?([^/]+)'
        match = re.search(domain_pattern, url)
        return match.group(1) if match else ""
    
    def _calculate_attribution_confidence(self, claim: str, sources: List[Source]) -> float:
        """Calculate confidence score for attribution."""
        if not sources:
            return 0.0
        
        # Calculate based on source reliability
        reliability_scores = [source.reliability_score for source in sources]
        avg_reliability = sum(reliability_scores) / len(reliability_scores)
        
        # Bonus for multiple sources
        source_count_bonus = min(0.2, len(sources) * 0.05)
        
        # Bonus for recent sources
        recency_bonus = self._calculate_recency_bonus(sources)
        
        confidence = avg_reliability + source_count_bonus + recency_bonus
        return min(1.0, confidence)
    
    def _calculate_recency_bonus(self, sources: List[Source]) -> float:
        """Calculate bonus for recent sources."""
        if not sources:
            return 0.0
        
        current_year = datetime.now().year
        recency_bonuses = []
        
        for source in sources:
            if source.publication_date:
                years_old = current_year - source.publication_date.year
                if years_old <= 1:
                    recency_bonuses.append(0.1)
                elif years_old <= 5:
                    recency_bonuses.append(0.05)
                else:
                    recency_bonuses.append(0.0)
            else:
                recency_bonuses.append(0.0)
        
        return sum(recency_bonuses) / len(recency_bonuses)
    
    def _determine_attribution_type(self, sources: List[Source]) -> str:
        """Determine the type of attribution."""
        if len(sources) == 0:
            return "none"
        elif len(sources) == 1:
            return "direct"
        elif len(sources) > 1:
            return "multiple"
        else:
            return "inferred"
    
    def get_attribution_stats(self) -> Dict[str, Any]:
        """Get statistics about attribution performance."""
        if not self.attribution_history:
            return {"total_attributions": 0}
        
        total_attributions = len(self.attribution_history)
        avg_confidence = sum(a.confidence_score for a in self.attribution_history) / total_attributions
        
        attribution_types = {}
        for attribution in self.attribution_history:
            attr_type = attribution.attribution_type
            attribution_types[attr_type] = attribution_types.get(attr_type, 0) + 1
        
        return {
            "total_attributions": total_attributions,
            "average_confidence": avg_confidence,
            "attribution_types": attribution_types
        } 