"""
LLM client for reasoning over sequence diagrams.
Integrates with Claude API, OpenAI, or local Ollama.
"""
import json
import re
from typing import Dict, Optional, List
from abc import ABC, abstractmethod

import requests

from config import (
    LLM_PROVIDER,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    VISION_MODEL,
    TEXT_MODEL,
)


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
    """Local Ollama integration for on-device, free inference.

    Uses two models:
      - ``vision_model`` (e.g. llava) when a diagram image is available, so the
        model actually *sees* the diagram.
      - ``text_model`` (e.g. qwen2.5) for pure-text reasoning and structured
        JSON output, which text models handle more reliably.
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        vision_model: str = VISION_MODEL,
        text_model: str = TEXT_MODEL,
    ):
        self.base_url = base_url
        self.vision_model = vision_model
        self.text_model = text_model

    def _generate(
        self,
        prompt: str,
        model: str,
        images: Optional[List[str]] = None,
        timeout: int = 300,
    ) -> str:
        """Call Ollama's /api/generate, optionally with images for vision models."""
        payload: Dict = {"model": model, "prompt": prompt, "stream": False}
        if images:
            payload["images"] = images
        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json().get("response", "")

    def _build_context(
        self,
        question: str,
        diagram_metadata: Dict,
        failure_scenarios: List[Dict],
    ) -> str:
        context = f"""You are an expert system architect analyzing a sequence diagram for operational dependencies and failure impacts.

DIAGRAM METADATA:
Title: {diagram_metadata.get('title', 'Unknown')}
Description: {diagram_metadata.get('description', '')}
Actors: {', '.join(diagram_metadata.get('actors', []))}
Critical Components: {', '.join(diagram_metadata.get('critical_components', []))}

SEQUENCE STEPS:"""
        for step in diagram_metadata.get('sequence_steps', []):
            context += (
                f"\n{step.get('num', '?')}. {step.get('from', '?')} -> "
                f"{step.get('to', '?')}: {step.get('action', '?')}"
            )
        if failure_scenarios:
            context += "\n\nKNOWN FAILURE SCENARIOS:"
            for scenario in failure_scenarios:
                context += (
                    f"\n- If {scenario.get('affected_step', '?')} fails "
                    f"({scenario.get('failure_type', '')}): impacts "
                    f"{scenario.get('impacted_steps', [])}"
                )
        context += f"\n\nUSER QUESTION: {question}"
        context += (
            "\n\nProvide a grounded, technical analysis without hallucination. "
            "Reference specific steps and actors."
        )
        return context

    def reason_over_diagram(
        self,
        question: str,
        diagram_image_base64: str,
        diagram_metadata: Dict,
        failure_scenarios: List[Dict] = None,
    ) -> str:
        """Reason over the diagram. Uses the vision model when an image is given."""
        if failure_scenarios is None:
            failure_scenarios = []

        context = self._build_context(question, diagram_metadata, failure_scenarios)

        try:
            if diagram_image_base64:
                return self._generate(
                    context, self.vision_model, images=[diagram_image_base64]
                ).strip() or "No response from Ollama"
            return self._generate(context, self.text_model).strip() or "No response from Ollama"
        except Exception as e:
            return f"Error calling Ollama: {str(e)}"

    def analyze_failure_impact(
        self,
        diagram_metadata: Dict,
        failure_component: str,
        failure_scenarios: List[Dict] = None,
    ) -> Dict:
        """Produce a structured failure-impact narrative using the text model."""
        if failure_scenarios is None:
            failure_scenarios = []

        prompt = f"""Analyze the failure impact if this component goes down: {failure_component}

Sequence steps:
{json.dumps(diagram_metadata.get('sequence_steps', []), indent=2)}

Known failure patterns:
{json.dumps(failure_scenarios, indent=2)}

Respond ONLY with JSON in exactly this structure:
{{
    "component": "{failure_component}",
    "failure_type": "what happens when it fails",
    "affected_steps": [step numbers],
    "business_impact": "impact on the end user",
    "recovery_strategy": "how the system can recover",
    "severity": "CRITICAL|HIGH|MEDIUM|LOW"
}}"""

        try:
            raw = self._generate(prompt, self.text_model)
            json_match = re.search(r'\{.*\}', raw, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return {"error": "Could not parse response", "raw": raw}
        except Exception as e:
            return {"error": str(e)}

    def narrate(self, prompt: str) -> str:
        """Free-form text generation helper (text model)."""
        try:
            return self._generate(prompt, self.text_model).strip()
        except Exception as e:
            return f"Error calling Ollama: {str(e)}"


def get_llm_client() -> LLMClient:
    """Factory function to get appropriate LLM client."""
    if LLM_PROVIDER == "anthropic":
        return ClaudeClient()
    elif LLM_PROVIDER == "ollama":
        return OllamaClient()
    else:
        raise ValueError(f"Unknown LLM provider: {LLM_PROVIDER}")
