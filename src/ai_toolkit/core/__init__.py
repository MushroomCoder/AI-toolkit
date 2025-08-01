"""
AI Toolkit Core

A comprehensive toolkit for hallucination reduction and agentic AI systems.
"""

__version__ = "1.0.0"
__author__ = "AI Toolkit Team"

# Import main modules
from . import hallucination_reduction
from . import context_optimization
from . import agentic_systems

# Import specific classes for easy access
from .hallucination_reduction.fact_verifier import FactVerifier
from .hallucination_reduction.confidence_scorer import ConfidenceScorer
from .hallucination_reduction.source_attributor import SourceAttributor
from .hallucination_reduction.grounding_checker import GroundingChecker
from .hallucination_reduction.hallucination_detector import HallucinationDetector

from .agentic_systems.agent_orchestrator import AgentOrchestrator
from .llm_integration import LLMOrchestrator, HuggingFaceLLM

__all__ = [
    # Modules
    "hallucination_reduction",
    "context_optimization", 
    "agentic_systems",
    
    # Classes
    "FactVerifier",
    "ConfidenceScorer",
    "SourceAttributor", 
    "GroundingChecker",
    "HallucinationDetector",
    "AgentOrchestrator",
    "LLMOrchestrator",
    "HuggingFaceLLM",
] 