# API Reference

## Hallucination Reduction Toolkit

### FactVerifier

The `FactVerifier` class provides multi-source fact verification capabilities.

#### Methods

##### `verify_claim(claim: str, context: Optional[str] = None) -> VerificationResult`

Verifies a claim against multiple sources.

**Parameters:**
- `claim` (str): The claim to verify
- `context` (Optional[str]): Additional context for verification

**Returns:**
- `VerificationResult`: Object containing verification details

**Example:**
```python
from hallucination_reduction import FactVerifier

verifier = FactVerifier()
result = await verifier.verify_claim("The Earth's radius is 6,371 kilometers")
print(f"Verified: {result.is_verified}")
print(f"Confidence: {result.confidence_score}")
```

##### `batch_verify(claims: List[str]) -> List[VerificationResult]`

Verifies multiple claims in parallel.

**Parameters:**
- `claims` (List[str]): List of claims to verify

**Returns:**
- `List[VerificationResult]`: List of verification results

### ConfidenceScorer

The `ConfidenceScorer` class provides uncertainty quantification for AI responses.

#### Methods

##### `score_response(response: str, context: Optional[str] = None, sources: Optional[List[str]] = None) -> ConfidenceScore`

Scores the confidence of an AI response.

**Parameters:**
- `response` (str): The AI response to score
- `context` (Optional[str]): Additional context
- `sources` (Optional[List[str]]): List of sources used

**Returns:**
- `ConfidenceScore`: Detailed confidence breakdown

**Example:**
```python
from hallucination_reduction import ConfidenceScorer

scorer = ConfidenceScorer()
score = await scorer.score_response("The population of Tokyo is 37.4 million people")
print(f"Overall confidence: {score.overall_score}")
print(f"Factual confidence: {score.factual_confidence}")
```

### HallucinationDetector

The `HallucinationDetector` class provides comprehensive hallucination detection.

#### Methods

##### `detect_hallucination(response: str, context: Optional[str] = None, sources: Optional[List[str]] = None) -> HallucinationResult`

Detects hallucinations in AI responses.

**Parameters:**
- `response` (str): The AI response to analyze
- `context` (Optional[str]): Additional context
- `sources` (Optional[List[str]]): List of sources

**Returns:**
- `HallucinationResult`: Detection results with evidence

**Example:**
```python
from hallucination_reduction import HallucinationDetector

detector = HallucinationDetector()
result = await detector.detect_hallucination("Dinosaurs still exist in the Amazon")
print(f"Is hallucination: {result.is_hallucination}")
print(f"Detection methods: {result.detection_methods}")
```

## Context Optimization Toolkit

### DynamicChunker

The `DynamicChunker` class provides intelligent text chunking.

#### Methods

##### `chunk_text(text: str, strategy: str = "semantic") -> List[Chunk]`

Chunks text using specified strategy.

**Parameters:**
- `text` (str): Text to chunk
- `strategy` (str): Chunking strategy ('semantic', 'fixed', 'paragraph', 'sentence')

**Returns:**
- `List[Chunk]`: List of text chunks

**Example:**
```python
from context_optimization import DynamicChunker

chunker = DynamicChunker()
chunks = chunker.chunk_text("Long text content...", strategy="semantic")
for chunk in chunks:
    print(f"Chunk: {chunk.text[:100]}...")
    print(f"Semantic score: {chunk.semantic_score}")
```

### ContextManager

The `ContextManager` class orchestrates context window optimization.

#### Methods

##### `optimize_context(content: str, query: str, target_size: Optional[int] = None) -> ContextWindow`

Optimizes context window for given content and query.

**Parameters:**
- `content` (str): Original content
- `query` (str): Query to optimize for
- `target_size` (Optional[int]): Target context size

**Returns:**
- `ContextWindow`: Optimized context window

**Example:**
```python
from context_optimization import ContextManager

manager = ContextManager()
optimized = await manager.optimize_context(
    "Long document content...",
    "What is the main topic?",
    target_size=1000
)
print(f"Optimization ratio: {optimized.optimization_ratio}")
```

## Agentic Systems Toolkit

### AgentOrchestrator

The `AgentOrchestrator` class provides multi-agent coordination.

#### Methods

##### `register_agent(agent_id: str, name: str, capabilities: List[str]) -> Agent`

Registers a new agent with the orchestrator.

**Parameters:**
- `agent_id` (str): Unique agent identifier
- `name` (str): Agent name
- `capabilities` (List[str]): List of agent capabilities

**Returns:**
- `Agent`: Created agent object

**Example:**
```python
from agentic_systems import AgentOrchestrator

orchestrator = AgentOrchestrator()
agent = orchestrator.register_agent(
    "fact_checker_001",
    "Fact Checker Agent",
    ["fact_verification", "source_validation"]
)
```

##### `submit_task(agent_id: str, task_type: str, payload: Dict[str, Any], priority: TaskPriority = TaskPriority.MEDIUM, deadline: Optional[datetime] = None, dependencies: Optional[List[str]] = None) -> str`

Submits a task to a specific agent.

**Parameters:**
- `agent_id` (str): Target agent ID
- `task_type` (str): Type of task
- `payload` (Dict[str, Any]): Task parameters
- `priority` (TaskPriority): Task priority
- `deadline` (Optional[datetime]): Task deadline
- `dependencies` (Optional[List[str]]): Task dependencies

**Returns:**
- `str`: Task ID

**Example:**
```python
task_id = await orchestrator.submit_task(
    "fact_checker_001",
    "fact_verification",
    {"claim": "The Earth is flat"},
    priority=TaskPriority.HIGH
)
```

##### `submit_workflow(workflow: Dict[str, Any]) -> str`

Submits a complex workflow with multiple tasks.

**Parameters:**
- `workflow` (Dict[str, Any]): Workflow definition

**Returns:**
- `str`: Workflow ID

**Example:**
```python
workflow = {
    "name": "Research Workflow",
    "steps": [
        {
            "agent_id": "web_searcher_001",
            "task_type": "web_search",
            "payload": {"query": "AI trends 2024"}
        },
        {
            "agent_id": "fact_checker_001",
            "task_type": "fact_verification",
            "payload": {"claim": "AI adoption increased"},
            "dependencies": [0]
        }
    ]
}
workflow_id = await orchestrator.submit_workflow(workflow)
```

### ToolIntegrator

The `ToolIntegrator` class provides tool integration capabilities.

#### Methods

##### `register_tool(tool: Tool) -> None`

Registers a new tool with the integrator.

**Parameters:**
- `tool` (Tool): Tool object to register

**Example:**
```python
from agentic_systems import ToolIntegrator, Tool

integrator = ToolIntegrator()

def web_search(query: str) -> Dict[str, Any]:
    # Implementation
    return {"results": [...]}

tool = Tool(
    name="web_search",
    description="Search the web for information",
    function=web_search,
    input_schema={"required": ["query"]},
    output_schema={"type": "object"}
)

integrator.register_tool(tool)
```

##### `execute_tool(tool_name: str, **kwargs) -> ToolResult`

Executes a tool with given parameters.

**Parameters:**
- `tool_name` (str): Name of tool to execute
- `**kwargs`: Tool parameters

**Returns:**
- `ToolResult`: Tool execution result

**Example:**
```python
result = await integrator.execute_tool("web_search", query="AI news")
if result.success:
    print(f"Results: {result.data}")
else:
    print(f"Error: {result.error}")
```

### MemoryManager

The `MemoryManager` class provides persistent memory management.

#### Methods

##### `store_memory(content: str, memory_type: str, importance: float = 0.5, metadata: Optional[Dict[str, Any]] = None) -> str`

Stores a new memory item.

**Parameters:**
- `content` (str): Memory content
- `memory_type` (str): Type of memory ('fact', 'experience', 'knowledge', 'task')
- `importance` (float): Memory importance (0.0-1.0)
- `metadata` (Optional[Dict[str, Any]]): Additional metadata

**Returns:**
- `str`: Memory ID

**Example:**
```python
from agentic_systems import MemoryManager

manager = MemoryManager()
memory_id = manager.store_memory(
    "The Earth's radius is 6,371 km",
    "fact",
    importance=0.9,
    metadata={"source": "NASA"}
)
```

##### `retrieve_memories(query: MemoryQuery) -> List[MemoryItem]`

Retrieves memories based on query.

**Parameters:**
- `query` (MemoryQuery): Memory query

**Returns:**
- `List[MemoryItem]`: Retrieved memories

**Example:**
```python
from agentic_systems import MemoryQuery

query = MemoryQuery(
    query="Earth radius",
    memory_types=["fact"],
    min_importance=0.5,
    max_results=5
)
memories = manager.retrieve_memories(query)
for memory in memories:
    print(f"Memory: {memory.content}")
```

### WorkflowAutomator

The `WorkflowAutomator` class provides workflow automation capabilities.

#### Methods

##### `register_task_handler(task_type: str, handler: Callable) -> None`

Registers a task handler for a specific task type.

**Parameters:**
- `task_type` (str): Type of task
- `handler` (Callable): Task handler function

**Example:**
```python
from agentic_systems import WorkflowAutomator

automator = WorkflowAutomator()

async def web_search_handler(query: str) -> Dict[str, Any]:
    # Implementation
    return {"results": [...]}

automator.register_task_handler("web_search", web_search_handler)
```

##### `create_workflow(name: str, description: str, steps: List[Dict[str, Any]]) -> str`

Creates a new workflow.

**Parameters:**
- `name` (str): Workflow name
- `description` (str): Workflow description
- `steps` (List[Dict[str, Any]]): Workflow steps

**Returns:**
- `str`: Workflow ID

**Example:**
```python
steps = [
    {
        "id": "step1",
        "name": "Search Web",
        "task_type": "web_search",
        "parameters": {"query": "AI trends"}
    },
    {
        "id": "step2",
        "name": "Analyze Results",
        "task_type": "data_analysis",
        "parameters": {"data": "$step1"},
        "dependencies": ["step1"]
    }
]

workflow_id = automator.create_workflow(
    "Research Workflow",
    "Research and analyze AI trends",
    steps
)
```

##### `execute_workflow(workflow_id: str) -> Dict[str, Any]`

Executes a workflow.

**Parameters:**
- `workflow_id` (str): ID of workflow to execute

**Returns:**
- `Dict[str, Any]`: Workflow execution results

**Example:**
```python
result = await automator.execute_workflow(workflow_id)
if result["status"] == "completed":
    print(f"Workflow completed in {result['execution_time']} seconds")
    print(f"Step results: {result['step_results']}")
```

## Data Structures

### VerificationResult

```python
@dataclass
class VerificationResult:
    claim: str
    is_verified: bool
    confidence_score: float
    supporting_sources: List[str]
    contradicting_sources: List[str]
    verification_time: float
    metadata: Dict[str, Any]
```

### ConfidenceScore

```python
@dataclass
class ConfidenceScore:
    overall_score: float
    factual_confidence: float
    logical_confidence: float
    source_confidence: float
    temporal_confidence: float
    uncertainty_factors: List[str]
    reliability_indicators: Dict[str, float]
    timestamp: datetime
```

### HallucinationResult

```python
@dataclass
class HallucinationResult:
    is_hallucination: bool
    confidence_score: float
    detection_methods: List[str]
    evidence: List[str]
    suggestions: List[str]
    timestamp: datetime
```

### Agent

```python
@dataclass
class Agent:
    id: str
    name: str
    capabilities: List[str]
    status: AgentStatus
    current_task: Optional[AgentTask] = None
    task_history: List[AgentTask] = field(default_factory=list)
    performance_metrics: Dict[str, float] = field(default_factory=dict)
```

### Tool

```python
@dataclass
class Tool:
    name: str
    description: str
    function: Callable
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    is_async: bool = False
    timeout: int = 30
```

### MemoryItem

```python
@dataclass
class MemoryItem:
    id: str
    content: str
    memory_type: str
    importance: float
    created_at: datetime
    accessed_at: datetime
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
```

## Error Handling

All components include comprehensive error handling:

- **Validation Errors**: Invalid parameters or configurations
- **Network Errors**: API call failures or timeouts
- **Resource Errors**: Memory or processing limitations
- **Dependency Errors**: Missing dependencies or circular references

## Performance Considerations

- **Async Operations**: Most operations are asynchronous for better performance
- **Caching**: Results are cached to avoid redundant computations
- **Batch Processing**: Multiple operations can be batched for efficiency
- **Resource Management**: Automatic cleanup of old data and failed operations

## Best Practices

1. **Error Handling**: Always check return values for success/failure
2. **Resource Cleanup**: Properly dispose of resources when done
3. **Configuration**: Use appropriate configuration for your use case
4. **Monitoring**: Use statistics methods to monitor performance
5. **Testing**: Test with various inputs to ensure robustness 