"""MiMo API Client — Dedicated wrapper for Xiaomi MiMo LLM."""
import os
from typing import List, Dict, Optional, Any
from openai import OpenAI


class MiMoClient:
    """Client for Xiaomi MiMo API integration.

    Supports both local and official API endpoints.
    Uses OpenAI-compatible API format.
    """

    MODELS = {
        "pro": "mimo-v2-pro",
        "flash": "mimo-v2-flash",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key or os.getenv("MIMO_API_KEY", "sk-mimo")
        self.base_url = base_url or os.getenv(
            "MIMO_BASE_URL", "https://api.xiaomimimo.com/v1"
        )
        self.model = model or os.getenv("MIMO_MODEL", "mimo-v2-pro")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
        **kwargs,
    ) -> str:
        """Send a chat completion request to MiMo API.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            temperature: Sampling temperature (0.0 - 2.0).
            max_tokens: Maximum tokens in response.
            stream: Whether to stream the response.
            **kwargs: Additional parameters for the API.

        Returns:
            The model's response text.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
            **kwargs,
        )

        if stream:
            return self._handle_stream(response)

        return response.choices[0].message.content

    def _handle_stream(self, response) -> str:
        """Handle streaming response."""
        collected = []
        for chunk in response:
            if chunk.choices[0].delta.content:
                collected.append(chunk.choices[0].delta.content)
        return "".join(collected)

    def analyze(self, text: str, task: str, system_prompt: Optional[str] = None) -> str:
        """Analyze text using MiMo's reasoning capabilities.

        Args:
            text: The text to analyze.
            task: Description of the analysis task.
            system_prompt: Optional custom system prompt.

        Returns:
            Analysis result as text.
        """
        sys_prompt = system_prompt or f"You are an expert analyst. Task: {task}"
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": text},
        ]
        return self.chat(messages, temperature=0.3)

    def summarize(self, text: str, max_length: int = 200) -> str:
        """Summarize text using MiMo.

        Args:
            text: Text to summarize.
            max_length: Approximate max summary length in words.

        Returns:
            Summary text.
        """
        messages = [
            {
                "role": "system",
                "content": f"Summarize the following text in approximately {max_length} words. Be concise and capture key points.",
            },
            {"role": "user", "content": text},
        ]
        return self.chat(messages, temperature=0.3)

    def extract_entities(self, text: str) -> str:
        """Extract named entities from text.

        Args:
            text: Text to extract entities from.

        Returns:
            Structured entity extraction result.
        """
        messages = [
            {
                "role": "system",
                "content": "Extract all named entities from the text. Categorize them as: PERSON, ORGANIZATION, LOCATION, DATE, TECHNOLOGY, OTHER. Return as a structured list.",
            },
            {"role": "user", "content": text},
        ]
        return self.chat(messages, temperature=0.1)

    def translate(self, text: str, target_language: str = "English") -> str:
        """Translate text to target language.

        Args:
            text: Text to translate.
            target_language: Target language for translation.

        Returns:
            Translated text.
        """
        messages = [
            {
                "role": "system",
                "content": f"Translate the following text to {target_language}. Maintain the original meaning and tone.",
            },
            {"role": "user", "content": text},
        ]
        return self.chat(messages, temperature=0.3)

    def generate_questions(self, text: str, count: int = 5) -> str:
        """Generate questions from text.

        Args:
            text: Source text to generate questions from.
            count: Number of questions to generate.

        Returns:
            Generated questions as text.
        """
        messages = [
            {
                "role": "system",
                "content": f"Generate {count} insightful questions based on the following text. Questions should test comprehension and critical thinking.",
            },
            {"role": "user", "content": text},
        ]
        return self.chat(messages, temperature=0.7)

    def health_check(self) -> Dict[str, Any]:
        """Check if the MiMo API is accessible.

        Returns:
            Dict with status and model info.
        """
        try:
            response = self.chat(
                [{"role": "user", "content": "Say 'OK' if you can hear me."}],
                max_tokens=10,
            )
            return {
                "status": "ok",
                "model": self.model,
                "base_url": self.base_url,
                "response": response[:50],
            }
        except Exception as e:
            return {
                "status": "error",
                "model": self.model,
                "base_url": self.base_url,
                "error": str(e),
            }
