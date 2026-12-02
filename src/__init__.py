
import os

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()


def generate_response(prompt: str) -> str:

    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    if not api_key:
        raise ValueError("OPENAI_API_KEY is not configured")

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    client = OpenAI(api_key=api_key)

    try:
        response = client.responses.create(
            model=model,
            input=prompt
        )

        return response.output_text

    except OpenAIError as error:
        raise RuntimeError(
            f"OpenAI API request failed: {error}"
        ) from error
