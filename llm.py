from dotenv import load_dotenv
from google import genai
from google.genai import types
import os

load_dotenv()


class LLM:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found")

        self.client = genai.Client(api_key=api_key)
        self.model = "gemini-3.6-flash"

        self.system_instruction = """
        You are AI Career Assistant.
        Your name is AI Career Assistant.
        You help users with career guidance, resumes,
        interview preparation, job searching, and technical learning.
        """

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )

        return response.text