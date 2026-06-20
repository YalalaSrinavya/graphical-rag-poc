"""
LLM client for reasoning over sequence diagrams.
Integrates with Claude API, OpenAI, or local Ollama.
"""
import json
from typing import Dict, Optional, List
from abc import ABC, abstractmethod

from config import LLM_PROVIDER, LLM_MODEL


class LLMClient(ABC):
    """Abstract base for LLM integrations."""

    @abstractmethod
    def reason_over_diagram(
        self,
        question: str,
        diagram_image_base64: str,
        diagram_metadata: Dict,
        failure_scenarios: List[Dict],
    ) -> str:
        """
        Generate a grounded reasoning response based on diagram and query.
        """
        pass

    @abstractmethod
    def analyze_failure_impact(
        self,
        diagram_metadata: Dict,
        failure_component: str,
        failure_scenarios: List[Dict],
    ) -> Dict:
        """
        Analyze and explain the impact of a component failure.
        """
        pass


class ClaudeClient(LLMClient):
    """Anthropic Claude integration for multimodal reasoning."""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize Claude client."""
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic not installed. Run: pip install anthropic")
        
        import os
        self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = LLM_MODEL

    def reason_over_diagram(
        self,
        question: str,
        diagram_image_base64: str,
        diagram_metadata: Dict,
        failure_scenarios: List[Dict] = None,
    ) -> str:
        """
        Query Claude with diagram image and question for structured reasoning.
        """
        if failure_scenarios is None:
            failure_scenarios = []

        # Construct context message
        context = f"""
You are an expert system architect analyzing a sequence diagram for operational dependencies and failure impacts.

DIAGRAM METADATA:
Title: {diagram_metadata.get('title', 'Unknown')}
Description: {diagram_metadata.get('description', '')}
Actors: {', '.join(diagram_metadata.get('actors', []))}
Critical Components: {', '.join(diagram_metadata.get('critical_components', []))}

SEQUENCE STEPS:
"""
        for step in diagram_metadata.get('sequence_steps', []):
            context += f"\n{step.get('num', '?')}. {step.get('from', '?')} → {step.get('to', '?')}: {step.get('action', '?')}"

        if failure_scenarios:
            context += "\n\nKNOWN FAILURE SCENARIOS:\n"
            for scenario in failure_scenarios:
                context += f"- If {scenario.get('affected_step', '?')} fails ({scenario.get('failure_type', '')}): "
                context += f"Impact on steps {scenario.get('impacted_steps', [])}\n"

        context += f"\n\nUSER QUESTION: {question}"
        context += "\n\nProvide a grounded, technical analysis without hallucination. Reference specific steps and actors."

        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": diagram_image_base64,
                                },
                            },
                            {
                                "type": "text",
                                "text": context
                            }
                        ],
                    }
                ],
            )
            return message.content[0].text
        except Exception as e:
            return f"Error calling Claude API: {str(e)}"

    def analyze_failure_impact(
        self,
        diagram_metadata: Dict,
        failure_component: str,
        failure_scenarios: List[Dict] = None,
    ) -> Dict:
        """
        Use Claude to analyze structured failure impact.
        """
        if failure_scenarios is None:
            failure_scenarios = []

        query = f"""
Analyze the failure impact if this component goes down: {failure_component}

Given the sequence diagram with these steps:
{json.dumps(diagram_metadata.get('sequence_steps', []), indent=2)}

And these known failure patterns:
{json.dumps(failure_scenarios, indent=2)}

Provide a JSON response with this structure:
{{
    "component": "{failure_component}",
    "failure_type": "description of what happens when it fails",
    "affected_steps": [list of step numbers],
    "business_impact": "description of impact on end user",
    "recovery_strategy": "how the system can recover",
    "severity": "CRITICAL|HIGH|MEDIUM|LOW"
}}
"""

        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                messages=[
                    {
                        "role": "user",
                        "content": query
                    }
                ],
            )
            
            response_text = message.content[0].text
            # Extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return {"error": "Could not parse response", "raw": response_text}
        except Exception as e:
            return {"error": str(e)}


class OllamaClient(LLMClient):
    """Local Ollama integration for on-device inference."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        """Initialize Ollama client."""
        try:
            import requests
        except ImportError:
            raise ImportError("requests not installed. Run: pip install requests")
        
        self.base_url = base_url
        self.model = LLM_MODEL  # e.g., "llama2-vision"

    def reason_over_diagram(
        self,
        question: str,
        diagram_image_base64: str,
        diagram_metadata: Dict,
        failure_scenarios: List[Dict] = None,
    ) -> str:
        """
        Query Ollama with diagram and question.
        
        Note: Ollama doesn't have native image support in the standard API.
        You would need to use a vision-capable model and prepare the image accordingly.
        """
        if failure_scenarios is None:
            failure_scenarios = []

        prompt = f"""
Analyze this sequence diagram:
Title: {diagram_metadata.get('title', 'Unknown')}
Steps: {json.dumps(diagram_metadata.get('sequence_steps', []))}

Question: {question}

Provide technical analysis:
"""
        
        try:
            import requests
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json().get("response", "No response from Ollama")
            else:
                return f"Ollama error: {response.status_code}"
        except Exception as e:
            return f"Error calling Ollama: {str(e)}"

    def analyze_failure_impact(
        self,
        diagram_metadata: Dict,
        failure_component: str,
        failure_scenarios: List[Dict] = None,
    ) -> Dict:
        """Analyze failure impact using Ollama."""
        if failure_scenarios is None:
            failure_scenarios = []

        prompt = f"""
Component failing: {failure_component}
Sequence steps: {json.dumps(diagram_metadata.get('sequence_steps', []))}

Provide impact analysis as JSON:
{{"component": ..., "affected_steps": [...], "severity": ...}}
"""
        
        try:
            import requests
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=60
            )
            
            if response.status_code == 200:
                raw_response = response.json().get("response", "")
                import re
                json_match = re.search(r'\{.*\}', raw_response, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
                return {"error": "Could not parse response", "raw": raw_response}
            else:
                return {"error": f"Ollama error: {response.status_code}"}
        except Exception as e:
            return {"error": str(e)}


def get_llm_client() -> LLMClient:
    """Factory function to get appropriate LLM client."""
    if LLM_PROVIDER == "anthropic":
        return ClaudeClient()
    elif LLM_PROVIDER == "ollama":
        return OllamaClient()
    else:
        raise ValueError(f"Unknown LLM provider: {LLM_PROVIDER}")
