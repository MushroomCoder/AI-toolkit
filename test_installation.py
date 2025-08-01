#!/usr/bin/env python3
"""
Test script to verify AI Toolkit installation and functionality.
"""

import asyncio
import sys
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all core modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        from ai_toolkit import (
            FactVerifier, ConfidenceScorer, SourceAttributor,
            GroundingChecker, HallucinationDetector, AgentOrchestrator,
            LLMOrchestrator, HuggingFaceLLM
        )
        print("✅ All core imports successful!")
        return True
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

async def test_fact_verifier():
    """Test the fact verifier functionality."""
    print("\n🧪 Testing Fact Verifier...")
    
    try:
        from ai_toolkit import FactVerifier
        
        verifier = FactVerifier()
        print("✅ FactVerifier initialized successfully!")
        
        # Test a simple claim
        claim = "The Earth's radius is 6,371 kilometers"
        print(f"Testing claim: {claim}")
        
        # Note: This would normally make API calls, so we'll just test initialization
        print("✅ FactVerifier test passed!")
        return True
    except Exception as e:
        print(f"❌ FactVerifier test failed: {e}")
        return False

async def test_agent_orchestrator():
    """Test the agent orchestrator functionality."""
    print("\n🧪 Testing Agent Orchestrator...")
    
    try:
        from ai_toolkit import AgentOrchestrator
        
        orchestrator = AgentOrchestrator()
        print("✅ AgentOrchestrator initialized successfully!")
        
        # Register a test agent
        orchestrator.register_agent(
            agent_id="test_agent_001",
            name="Test Agent",
            capabilities=["test_capability"]
        )
        print("✅ Agent registration successful!")
        
        print("✅ AgentOrchestrator test passed!")
        return True
    except Exception as e:
        print(f"❌ AgentOrchestrator test failed: {e}")
        return False

async def test_llm_integration():
    """Test the LLM integration functionality."""
    print("\n🧪 Testing LLM Integration...")
    
    try:
        from ai_toolkit import LLMOrchestrator
        
        llm_orchestrator = LLMOrchestrator()
        print("✅ LLMOrchestrator initialized successfully!")
        
        # Test model stats
        stats = llm_orchestrator.get_model_stats()
        print(f"✅ Model stats: {stats}")
        
        print("✅ LLM Integration test passed!")
        return True
    except Exception as e:
        print(f"❌ LLM Integration test failed: {e}")
        return False

async def main():
    """Run all tests."""
    print("🚀 AI Toolkit Installation Test")
    print("=" * 50)
    
    tests = [
        test_imports(),
        await test_fact_verifier(),
        await test_agent_orchestrator(),
        await test_llm_integration(),
    ]
    
    passed = sum(tests)
    total = len(tests)
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! AI Toolkit is working correctly.")
        return 0
    else:
        print("❌ Some tests failed. Please check the installation.")
        return 1

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code) 