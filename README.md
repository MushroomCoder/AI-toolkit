# AI Toolkit

A comprehensive toolkit for AI hallucination reduction and agentic systems with real LLM integration.

## 🚀 Features

### Hallucination Reduction
- **Multi-source verification**: Cross-reference information across databases
- **Confidence scoring**: Quantify uncertainty in AI responses
- **Source attribution**: Track information provenance
- **Real-time fact-checking**: Validate claims against trusted sources

### Context Optimization
- **Dynamic chunking**: Intelligent text segmentation
- **Semantic retrieval**: Context-aware information retrieval
- **Memory compression**: Efficient knowledge representation
- **Priority-based selection**: Focus on most relevant information

### Agentic Systems
- **Multi-agent coordination**: Orchestrate complex workflows
- **Tool integration**: Connect to external APIs and databases
- **State management**: Persistent agent memory and knowledge
- **Task decomposition**: Break complex problems into manageable steps

### Real LLM Integration
- **Hugging Face Models**: GPT-2, DialoGPT, BART, RoBERTa
- **Content Generation**: Real AI-powered text generation
- **Sentiment Analysis**: Advanced emotion detection
- **Text Summarization**: Intelligent content summarization

## 📁 Project Structure

```
ai-toolkit/
├── src/
│   └── ai_toolkit/
│       ├── core/                    # Core AI components
│       │   ├── agentic_systems/     # Multi-agent coordination
│       │   ├── context_optimization/ # Context management
│       │   ├── hallucination_reduction/ # Hallucination detection
│       │   └── llm_integration.py   # Real LLM integration
│       ├── api/                     # REST API endpoints
│       ├── cli/                     # Command-line interface
│       ├── models/                  # Data models
│       └── utils/                   # Utility functions
├── examples/
│   ├── basic/                       # Basic usage examples
│   └── advanced/                    # Advanced use cases
├── tests/
│   ├── unit/                        # Unit tests
│   └── integration/                 # Integration tests
├── docs/
│   ├── api/                         # API documentation
│   ├── user_guide/                  # User guides
│   └── development/                 # Development docs
├── scripts/                         # Utility scripts
├── configs/                         # Configuration files
├── deployment/                      # Deployment configurations
└── logs/                           # Application logs
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- pip
- Virtual environment (recommended)

### Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/ai-toolkit/ai-toolkit.git
   cd ai-toolkit
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -e .
   ```

4. **Configure Hugging Face token**
   ```bash
   export HUGGINGFACE_TOKEN="your_token_here"
   ```

## 🚀 Quick Usage

### Command Line Interface

```bash
# Run demos
ai-toolkit hallucination
ai-toolkit agentic
ai-toolkit llm

# Verify claims
ai-toolkit verify "The Earth's radius is 6,371 kilometers"

# Analyze sentiment
ai-toolkit analyze "I love this AI technology!"

# Generate content
ai-toolkit generate "Write about artificial intelligence"
```

### Python API

```python
from ai_toolkit import FactVerifier, AgentOrchestrator, LLMOrchestrator

# Verify a claim
verifier = FactVerifier()
result = await verifier.verify_claim("The speed of light is 299,792,458 m/s")

# Use agentic systems
orchestrator = AgentOrchestrator()
orchestrator.register_agent("fact_checker", "Fact Checker", ["fact_verification"])

# Generate content with LLM
llm = LLMOrchestrator()
response = await llm.generate_content("Explain quantum computing")
```

## 🧪 Running Demos

### Hallucination Detection Demo
```bash
python scripts/run_demos.py hallucination
```

### Agentic Systems Demo
```bash
python scripts/run_demos.py agentic
```

### LLM Integration Demo
```bash
python scripts/run_demos.py llm
```

## 🔧 Configuration

### Environment Variables
- `HUGGINGFACE_TOKEN`: Your Hugging Face API token
- `LOG_LEVEL`: Logging level (DEBUG, INFO, WARNING, ERROR)

### Configuration Files
- `src/ai_toolkit/config.py`: Main configuration
- `configs/`: Additional configuration files

## 🧪 Testing

```bash
# Run all tests
pytest

# Run specific test categories
pytest tests/unit/
pytest tests/integration/

# Run with coverage
pytest --cov=src/ai_toolkit
```

## 📚 Documentation

- [API Reference](docs/api/)
- [User Guide](docs/user_guide/)
- [Development Guide](docs/development/)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

See [CONTRIBUTING.md](docs/development/CONTRIBUTING.md) for detailed guidelines.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Hugging Face for providing the model APIs
- The open-source community for inspiration and tools
- Contributors and users of this toolkit

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/ai-toolkit/ai-toolkit/issues)
- **Discussions**: [GitHub Discussions](https://github.com/ai-toolkit/ai-toolkit/discussions)
- **Email**: team@ai-toolkit.com

---

**Made with ❤️ by the AI Toolkit Team** 