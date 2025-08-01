"""
Agent Factory

Factory for creating and managing different types of agents.
"""

from typing import Dict, List, Optional, Any, Type
from dataclasses import dataclass
from datetime import datetime
from pydantic import BaseModel, Field
from loguru import logger

@dataclass
class AgentTemplate:
    """Template for creating agents."""
    name: str
    description: str
    capabilities: List[str]
    default_config: Dict[str, Any]
    agent_class: Optional[Type] = None

class AgentFactory(BaseModel):
    """Factory for creating and managing different types of agents."""
    
    name: str = "AgentFactory"
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        self.agent_templates: Dict[str, AgentTemplate] = {}
        self.created_agents: Dict[str, Any] = {}
        self.creation_history = []
    
    def register_agent_template(self, template: AgentTemplate) -> None:
        """Register a new agent template."""
        self.agent_templates[template.name] = template
        logger.info(f"Registered agent template: {template.name}")
    
    def create_agent(self, template_name: str, agent_id: str, 
                    config: Optional[Dict[str, Any]] = None) -> Any:
        """Create an agent using a template."""
        if template_name not in self.agent_templates:
            raise ValueError(f"Agent template '{template_name}' not found")
        
        template = self.agent_templates[template_name]
        
        # Merge default config with provided config
        final_config = template.default_config.copy()
        if config:
            final_config.update(config)
        
        # Create agent instance
        if template.agent_class:
            agent = template.agent_class(**final_config)
        else:
            # Create a generic agent
            agent = self._create_generic_agent(agent_id, template, final_config)
        
        # Store created agent
        self.created_agents[agent_id] = {
            "template": template_name,
            "agent": agent,
            "config": final_config,
            "created_at": datetime.now()
        }
        
        self.creation_history.append({
            "agent_id": agent_id,
            "template": template_name,
            "created_at": datetime.now()
        })
        
        logger.info(f"Created agent: {agent_id} using template: {template_name}")
        return agent
    
    def _create_generic_agent(self, agent_id: str, template: AgentTemplate, 
                             config: Dict[str, Any]) -> Dict[str, Any]:
        """Create a generic agent when no specific class is provided."""
        return {
            "id": agent_id,
            "name": template.name,
            "capabilities": template.capabilities,
            "config": config,
            "status": "idle",
            "created_at": datetime.now()
        }
    
    def get_agent(self, agent_id: str) -> Optional[Any]:
        """Get a created agent by ID."""
        if agent_id in self.created_agents:
            return self.created_agents[agent_id]["agent"]
        return None
    
    def list_agent_templates(self) -> List[Dict[str, Any]]:
        """List all available agent templates."""
        return [
            {
                "name": template.name,
                "description": template.description,
                "capabilities": template.capabilities
            }
            for template in self.agent_templates.values()
        ]
    
    def list_created_agents(self) -> List[Dict[str, Any]]:
        """List all created agents."""
        return [
            {
                "agent_id": agent_id,
                "template": info["template"],
                "created_at": info["created_at"].isoformat()
            }
            for agent_id, info in self.created_agents.items()
        ]
    
    def get_factory_stats(self) -> Dict[str, Any]:
        """Get statistics about the agent factory."""
        return {
            "total_templates": len(self.agent_templates),
            "total_agents_created": len(self.created_agents),
            "creation_history": len(self.creation_history)
        } 