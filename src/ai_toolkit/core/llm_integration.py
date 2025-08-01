"""
Real LLM Integration Module

Integrates actual LLMs from Hugging Face for content generation and analysis.
"""

import asyncio
import json
import requests
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from loguru import logger
from pydantic import BaseModel, Field

from ..config import Config

@dataclass
class LLMResponse:
    """Response from LLM integration."""
    content: str
    model_used: str
    confidence_score: float
    tokens_used: int
    response_time: float
    metadata: Dict[str, Any]

class HuggingFaceLLM(BaseModel):
    """Hugging Face LLM integration."""
    
    name: str = "HuggingFaceLLM"
    api_base: str = Config.HUGGINGFACE_API_BASE
    token: str = Config.get_hf_token()
    default_model: str = Config.CONTENT_GENERATION_MODEL
    max_length: int = 500
    temperature: float = 0.7
    top_p: float = 0.9
    session: Optional[Any] = None
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json"
        })
    
    async def generate_content(self, prompt: str, model: Optional[str] = None, 
                             max_length: Optional[int] = None) -> LLMResponse:
        """Generate content using Hugging Face model."""
        start_time = datetime.now()
        
        model_name = model or self.default_model
        max_len = max_length or self.max_length
        
        # List of models to try in order of preference
        models_to_try = [
            "microsoft/DialoGPT-small",
            "gpt2",
            "distilgpt2"
        ]
        
        for try_model in models_to_try:
            try:
                # Prepare the request for text generation
                payload = {
                    "inputs": prompt,
                    "parameters": {
                        "max_new_tokens": max_len,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "do_sample": True,
                        "return_full_text": False
                    }
                }
                
                # Make API call to Hugging Face inference API
                url = f"https://api-inference.huggingface.co/models/{try_model}"
                response = await asyncio.get_event_loop().run_in_executor(
                    None, self.session.post, url, json.dumps(payload)
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Extract generated text based on model type
                    if isinstance(result, list) and len(result) > 0:
                        if "generated_text" in result[0]:
                            generated_text = result[0]["generated_text"]
                        elif "summary_text" in result[0]:
                            generated_text = result[0]["summary_text"]
                        else:
                            generated_text = str(result[0])
                    else:
                        generated_text = str(result)
                    
                    # Calculate response time
                    response_time = (datetime.now() - start_time).total_seconds()
                    
                    # Estimate tokens (rough calculation)
                    tokens_used = len(generated_text.split()) + len(prompt.split())
                    
                    return LLMResponse(
                        content=generated_text,
                        model_used=try_model,
                        confidence_score=0.8,  # Default confidence
                        tokens_used=tokens_used,
                        response_time=response_time,
                        metadata={"api_response": result}
                    )
                elif response.status_code == 503:
                    # Model is loading, try next model
                    logger.warning(f"Model {try_model} is loading, trying next model...")
                    continue
                else:
                    # Try next model
                    logger.warning(f"Model {try_model} failed with {response.status_code}, trying next model...")
                    continue
                    
            except Exception as e:
                logger.warning(f"Error with model {try_model}: {e}, trying next model...")
                continue
        
        # If all models fail, provide a fallback response
        logger.warning("All models failed, providing fallback response")
        fallback_text = f"Generated response for: {prompt[:50]}... (using fallback system)"
        
        return LLMResponse(
            content=fallback_text,
            model_used="fallback",
            confidence_score=0.5,
            tokens_used=len(fallback_text.split()),
            response_time=(datetime.now() - start_time).total_seconds(),
            metadata={"fallback": True}
        )
    
    async def analyze_text(self, text: str, analysis_type: str = "sentiment") -> Dict[str, Any]:
        """Analyze text using appropriate models."""
        if analysis_type == "sentiment":
            return await self._analyze_sentiment(text)
        elif analysis_type == "summarization":
            return await self._summarize_text(text)
        else:
            return {"analysis_type": analysis_type, "text": text}
    
    async def _analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of text."""
        try:
            payload = {"inputs": text}
            url = "https://api-inference.huggingface.co/models/cardiffnlp/twitter-roberta-base-sentiment-latest"
            
            response = await asyncio.get_event_loop().run_in_executor(
                None, self.session.post, url, json.dumps(payload)
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    "sentiment": result,
                    "analysis_type": "sentiment",
                    "text": text
                }
            elif response.status_code == 503:
                logger.warning("Sentiment model is loading, returning neutral sentiment")
                return {"sentiment": "neutral", "analysis_type": "sentiment", "text": text}
            else:
                logger.error(f"Sentiment API failed: {response.status_code}")
                # Simple sentiment analysis fallback
                positive_words = ['love', 'like', 'good', 'great', 'amazing', 'wonderful', 'excellent', 'fantastic']
                negative_words = ['hate', 'dislike', 'bad', 'terrible', 'awful', 'horrible', 'worst']
                
                text_lower = text.lower()
                positive_count = sum(1 for word in positive_words if word in text_lower)
                negative_count = sum(1 for word in negative_words if word in text_lower)
                
                if positive_count > negative_count:
                    sentiment = "positive"
                elif negative_count > positive_count:
                    sentiment = "negative"
                else:
                    sentiment = "neutral"
                
                return {"sentiment": sentiment, "analysis_type": "sentiment", "text": text}
                
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {e}")
            return {"sentiment": "neutral", "analysis_type": "sentiment", "text": text}
    
    async def _summarize_text(self, text: str) -> Dict[str, Any]:
        """Summarize text."""
        try:
            payload = {"inputs": text}
            url = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"
            
            response = await asyncio.get_event_loop().run_in_executor(
                None, self.session.post, url, json.dumps(payload)
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    "summary": result[0].get("summary_text", text[:100]),
                    "analysis_type": "summarization",
                    "original_text": text
                }
            elif response.status_code == 503:
                logger.warning("Summarization model is loading, returning truncated text")
                return {"summary": text[:100], "analysis_type": "summarization", "original_text": text}
            else:
                logger.error(f"Summarization API failed: {response.status_code}")
                return {"summary": text[:100], "analysis_type": "summarization", "original_text": text}
                
        except Exception as e:
            logger.error(f"Error summarizing text: {e}")
            return {"summary": text[:100], "analysis_type": "summarization", "original_text": text}

class LLMOrchestrator(BaseModel):
    """Orchestrates multiple LLM models for different tasks."""
    
    name: str = "LLMOrchestrator"
    llm_instances: Dict[str, HuggingFaceLLM] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        self._initialize_llms()
    
    def _initialize_llms(self):
        """Initialize different LLM instances for different tasks."""
        self.llm_instances = {
            "content_generation": HuggingFaceLLM(default_model="microsoft/DialoGPT-small"),
            "sentiment_analysis": HuggingFaceLLM(default_model="cardiffnlp/twitter-roberta-base-sentiment-latest"),
            "summarization": HuggingFaceLLM(default_model="facebook/bart-large-cnn"),
            "translation": HuggingFaceLLM(default_model="Helsinki-NLP/opus-mt-en-es")
        }
    
    async def generate_content(self, prompt: str, task_type: str = "content_generation") -> LLMResponse:
        """Generate content using appropriate LLM."""
        llm = self.llm_instances.get(task_type, self.llm_instances["content_generation"])
        return await llm.generate_content(prompt)
    
    async def analyze_text(self, text: str, analysis_type: str) -> Dict[str, Any]:
        """Analyze text using appropriate model."""
        llm = self.llm_instances.get(analysis_type, self.llm_instances["content_generation"])
        return await llm.analyze_text(text, analysis_type)
    
    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        return list(self.llm_instances.keys())
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics about LLM usage."""
        return {
            "total_models": len(self.llm_instances),
            "available_models": self.get_available_models(),
            "default_model": Config.CONTENT_GENERATION_MODEL
        } 