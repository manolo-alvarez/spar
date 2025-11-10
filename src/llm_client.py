# src/llm_client.py
from openai import OpenAI
import json
import os
from typing import Optional, Dict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class LlamaServerClient:
    """Client for Together AI using OpenAI-compatible API"""
    
    def __init__(self, base_url=None, model_name=None):
        # Use Together AI by default
        api_key = os.getenv("TOGETHER_API_KEY")
        if not api_key:
            raise ValueError("TOGETHER_API_KEY not found in environment variables")
        
        self.client = OpenAI(
            base_url="https://api.together.xyz/v1",
            api_key=api_key
        )
        # Allow model to be configured via environment variable or parameter
        default_model = os.getenv("TOGETHER_MODEL", "Qwen/Qwen3-Next-80B-A3B-Thinking")
        self.model_name = model_name or default_model
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, 
                 max_tokens: int = 16384, temperature: float = 0.6) -> str:
        """Generate completion"""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            content = response.choices[0].message.content
            
            # Clean up thinking tokens from Qwen3-Next reasoning model
            content = self._remove_thinking_tokens(content)
            
            return content
        except Exception as e:
            print(f"Error calling Together AI: {e}")
            return ""
    
    def _remove_thinking_tokens(self, text: str) -> str:
        """Remove <think>...</think> tags from reasoning model output"""
        import re
        # Remove complete thinking sections with multiline support
        cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        # Remove incomplete thinking sections (if response was truncated)
        cleaned = re.sub(r'<think>.*$', '', cleaned, flags=re.DOTALL)
        # Clean up extra whitespace
        cleaned = re.sub(r'\n\s*\n', '\n\n', cleaned)
        return cleaned.strip()
    
    def solve_math_problem(self, question: str, retrieved_memories: str = "") -> Dict:
        """Solve a math problem with optional memory context"""
        
        # Base system prompt with anti-copying enforcement
        system_prompt = """You are a math problem solver. Solve problems step-by-step using clear reasoning.

Format your response as:
REASONING: <show your step-by-step calculations>
ANSWER: <final numeric answer only>"""
        
        # Add memory context if provided, with explicit warnings
        if retrieved_memories:
            system_prompt += f"\n\n{retrieved_memories}"
            system_prompt += "\n**Remember**: The hints above provide STRATEGIES ONLY. You must calculate the answer yourself using your own arithmetic."
        
        prompt = f"## Problem:\n{question}\n\n## Your Solution:"
        
        response = self.generate(prompt, system_prompt, temperature=0.0)
        
        # Parse response
        reasoning = ""
        answer = ""
        
        if "REASONING:" in response and "ANSWER:" in response:
            parts = response.split("ANSWER:")
            reasoning = parts[0].replace("REASONING:", "").strip()
            answer = parts[1].strip()
        else:
            reasoning = response
            # Try to extract last number
            import re
            numbers = re.findall(r'-?\d+\.?\d*', response)
            answer = numbers[-1] if numbers else ""
        
        return {
            'reasoning': reasoning,
            'answer': answer,
            'full_response': response
        }

class JudgeClient(LlamaServerClient):
    """Client for judge model - uses same Together AI setup"""
    
    def __init__(self, base_url=None, model_name=None):
        # Use the same model as the main client
        super().__init__(base_url=base_url, model_name=model_name)
