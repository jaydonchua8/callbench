from .context import ContextAgent
from .graph import GraphAgent
from .llm import AnthropicAgent, OpenAIAgent

AGENTS = {"graph": GraphAgent, "context": ContextAgent, "anthropic": AnthropicAgent, "openai": OpenAIAgent}
