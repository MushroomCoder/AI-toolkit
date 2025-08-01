"""
AI Toolkit CLI

Command-line interface for the AI Toolkit.
"""

import sys
import asyncio
from pathlib import Path
from typing import Optional

# Add the src directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ai_toolkit.core import (
    FactVerifier, ConfidenceScorer, SourceAttributor,
    GroundingChecker, HallucinationDetector
)
from ai_toolkit.core.agentic_systems import AgentOrchestrator
from ai_toolkit.core.llm_integration import LLMOrchestrator


def main():
    """Main CLI entry point."""
    if len(sys.argv) < 2:
        print("AI Toolkit - Comprehensive AI Tools")
        print("=" * 50)
        print("Available commands:")
        print("  hallucination  - Run hallucination detection demo")
        print("  agentic       - Run agentic systems demo")
        print("  llm           - Run LLM integration demo")
        print("  verify        - Verify a claim")
        print("  analyze       - Analyze text sentiment")
        print("  generate      - Generate content with LLM")
        print("  help          - Show this help message")
        return

    command = sys.argv[1].lower()

    if command == "hallucination":
        asyncio.run(run_hallucination_demo())
    elif command == "agentic":
        asyncio.run(run_agentic_demo())
    elif command == "llm":
        asyncio.run(run_llm_demo())
    elif command == "verify":
        if len(sys.argv) < 3:
            print("Usage: ai-toolkit verify <claim>")
            return
        claim = sys.argv[2]
        asyncio.run(verify_claim(claim))
    elif command == "analyze":
        if len(sys.argv) < 3:
            print("Usage: ai-toolkit analyze <text>")
            return
        text = sys.argv[2]
        asyncio.run(analyze_sentiment(text))
    elif command == "generate":
        if len(sys.argv) < 3:
            print("Usage: ai-toolkit generate <prompt>")
            return
        prompt = sys.argv[2]
        asyncio.run(generate_content(prompt))
    elif command == "help":
        print("AI Toolkit - Comprehensive AI Tools")
        print("=" * 50)
        print("Available commands:")
        print("  hallucination  - Run hallucination detection demo")
        print("  agentic       - Run agentic systems demo")
        print("  llm           - Run LLM integration demo")
        print("  verify        - Verify a claim")
        print("  analyze       - Analyze text sentiment")
        print("  generate      - Generate content with LLM")
        print("  help          - Show this help message")
    else:
        print(f"Unknown command: {command}")
        print("Use 'ai-toolkit help' for available commands")


async def run_hallucination_demo():
    """Run hallucination detection demo."""
    print("Running Hallucination Detection Demo...")
    # Import and run the demo
    import sys
    sys.path.append('.')
    from examples.basic.hallucination_demo import main
    await main()


async def run_agentic_demo():
    """Run agentic systems demo."""
    print("Running Agentic Systems Demo...")
    # Import and run the demo
    import sys
    sys.path.append('.')
    from examples.basic.agentic_demo import main
    await main()


async def run_llm_demo():
    """Run LLM integration demo."""
    print("Running LLM Integration Demo...")
    # Import and run the demo
    import sys
    sys.path.append('.')
    from examples.basic.llm_integration_demo import main
    await main()


async def verify_claim(claim: str):
    """Verify a specific claim."""
    print(f"Verifying claim: {claim}")
    verifier = FactVerifier()
    result = await verifier.verify_claim(claim)
    print(f"Verification result: {result.is_verified}")
    print(f"Confidence score: {result.confidence_score}")


async def analyze_sentiment(text: str):
    """Analyze sentiment of text."""
    print(f"Analyzing sentiment: {text}")
    llm_orchestrator = LLMOrchestrator()
    result = await llm_orchestrator.analyze_text(text, "sentiment")
    print(f"Sentiment analysis result: {result}")


async def generate_content(prompt: str):
    """Generate content with LLM."""
    print(f"Generating content for: {prompt}")
    try:
        llm_orchestrator = LLMOrchestrator()
        result = await llm_orchestrator.generate_content(prompt)
        print(f"Generated content: {result.content}")
    except Exception as e:
        print(f"❌ LLM generation failed: {e}")
        print("💡 This is expected for free Hugging Face models. Try with a paid model or different endpoint.")


if __name__ == "__main__":
    main() 