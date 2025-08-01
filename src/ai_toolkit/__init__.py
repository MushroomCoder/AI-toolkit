"""
AI Toolkit

A comprehensive toolkit for AI hallucination reduction and agentic systems.
"""

__version__ = "1.0.0"
__author__ = "AI Toolkit Team"
__email__ = "team@ai-toolkit.com"

# Import main components
from .core import (
    FactVerifier,
    ConfidenceScorer,
    SourceAttributor,
    GroundingChecker,
    HallucinationDetector,
)

from .core.agentic_systems import AgentOrchestrator
from .core.llm_integration import LLMOrchestrator, HuggingFaceLLM

__all__ = [
    "FactVerifier",
    "ConfidenceScorer", 
    "SourceAttributor",
    "GroundingChecker",
    "HallucinationDetector",
    "AgentOrchestrator",
    "LLMOrchestrator",
    "HuggingFaceLLM",
] 