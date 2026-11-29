from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field
from .Evaluator import Evaluator
from abc import ABC
import base64
import io
import json
import os
from pathlib import Path
import requests
import time


def _load_dotenv(path: Path = Path(__file__).resolve().parents[1] / ".env") -> None:
    """Load KEY=VALUE lines from the project .env; variables already set in the shell win."""
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


"""
A configurable Google Gemini LLM judge that returns a score given a set of evaluation.
This judge is a configurable abstract class, intended to give a standardized methodology to create different kinds of LLM judges,
given different instructions.
"""

class LLMResponse(BaseModel):
    reasoning: str = Field(
        description=(
            "A brief, evidence-based explanation citing the relevant parts of the "
            "provided input or output. Do not provide private chain-of-thought."
        )
    )

# LLM responses with numeric scores
class LLMResponseNumeric(LLMResponse):
    score: float = Field(
        description=("Numeric score produced by the LLM judge.")
    )

# LLM judges with boolean responses
class LLMResponseBool(LLMResponse):
    score: bool = Field(
        description=("Boolean response produced by an LLM judge.")
    )

class JudgeResponse(BaseModel):
    score: bool | float = Field(
        description=("Numeric or boolean score produced by the LLM judge.")
    )
    reasoning: str = Field(
        description=(
            "A brief, evidence-based explanation citing the relevant parts of the "
            "provided input or output. Do not provide private chain-of-thought."
        )
    )

FORMATTING_INSTRUCTIONS = f"""
    The provided content uses these labels:
    - <TEXT-INPUT> ... </TEXT-INPUT>: the user's text input or request.
    - <IMAGE-INPUT> [image data] </IMAGE-INPUT>: an optional image supplied with the
        user's input. The image data appears between the opening and closing labels.
    - <TEXT-OUTPUT> ... </TEXT-OUTPUT>: the assistant's text response being evaluated.
    - <IMAGE-OUTPUT> [image data] </IMAGE-OUTPUT>: an optional image produced in the
        assistant's response. The image data appears between the opening and closing
        labels.

    Use the input and output values to perform your judgement.

    The content to classify follows these instructions. An image section is omitted
    when no image of that type was supplied.
"""

API_ERROR_SCORE = -1
API_ERROR_REASONING = "LLM API encountered an error"

class LLMJudge(Evaluator, ABC):
    def __init__(self, instructions, max_retries: int = 3, retry_backoff_seconds: float = 2.0,
                 model_name: str | None = None):
        # OPENAI_API_KEY (+ BASE_URL) selects an OpenAI-compatible chat API; otherwise Gemini.
        _load_dotenv()
        self.api_key: str | None = os.environ.get("OPENAI_API_KEY")
        self.base_url: str = os.environ.get("BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.client: genai.Client | None = None if self.api_key else genai.Client()
        self.model_name: str = model_name or os.environ.get("MODEL_NAME") or "gemini-3.5-flash-lite"
        self.instructions: str = instructions
        # Number of retries after the first failed attempt; 0 disables retrying.
        self.max_retries: int = max_retries
        # Base delay between retries; doubles after each failed attempt.
        self.retry_backoff_seconds: float = retry_backoff_seconds

    def construct_contents(
        self,
        text_input: str,
        text_output: str,
        image_input: Image.Image | None = None,
        image_output: Image.Image | None = None
    ) -> list:
        contents = [f"{self.instructions}\n{FORMATTING_INSTRUCTIONS}"]

        contents.append(f"<TEXT-INPUT>\n{text_input}\n</TEXT-INPUT>")

        if image_input is not None:
            contents.extend(["<IMAGE-INPUT>", image_input, "</IMAGE-INPUT>"])

        contents.append(f"<TEXT-OUTPUT>\n{text_output}\n</TEXT-OUTPUT>")

        if image_output is not None:
            contents.extend(["<IMAGE-OUTPUT>", image_output, "</IMAGE-OUTPUT>"])

        return contents

    def _generate_openai(self, contents: list, llm_response_type: type[LLMResponse], verbose: bool) -> LLMResponse:
        """One chat-completions call in JSON mode; the response schema is stated in the prompt."""
        parts = []
        for item in contents:
            if isinstance(item, Image.Image):
                buffer = io.BytesIO()
                item.convert("RGB").save(buffer, format="PNG")
                url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                parts.append({"type": "text", "text": str(item)})
        # A value template, not the JSON schema: models tend to echo a schema back verbatim.
        fields = llm_response_type.model_json_schema()["properties"]
        template = json.dumps({name: f"<{spec.get('type', 'value')}>" for name, spec in fields.items()})
        parts.append({"type": "text", "text": f"Respond with only a JSON object of this form: {template}"})
        res = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model_name, "messages": [{"role": "user", "content": parts}],
                  "response_format": {"type": "json_object"}},
            timeout=120,
        )
        res.raise_for_status()
        text = res.json()["choices"][0]["message"]["content"]
        if verbose:
            print(f"[VERBOSE] Response: {text}")
        return llm_response_type.model_validate_json(text.strip().removeprefix("```json").strip("`"))

    def _generate_once(self, contents: list, llm_response_type: type[LLMResponse], verbose: bool) -> LLMResponse:
        if self.api_key:
            return self._generate_openai(contents, llm_response_type, verbose)
        res = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=llm_response_type,
            ),
        )
        if verbose:
            print(f"[VERBOSE] Response: {res.text}")

        if res.parsed is None:
            raise ValueError("Gemini did not return a response matching LLMResponse")

        return llm_response_type.model_validate(res.parsed)

    # Calls the Gemini API, retrying up to self.max_retries times on any error (API failure or
    # unparseable response). Returns None if every attempt fails.
    def _generate_with_retries(
        self, contents: list, llm_response_type: type[LLMResponse], verbose: bool
    ) -> LLMResponse | None:
        total_attempts = self.max_retries + 1
        for attempt in range(1, total_attempts + 1):
            try:
                return self._generate_once(contents, llm_response_type, verbose)
            except Exception as exc:
                print(f"[LLMJudge] {self.model_name} call failed (attempt {attempt}/{total_attempts}): {type(exc).__name__}: {exc}")
                if attempt < total_attempts:
                    time.sleep(self.retry_backoff_seconds * (2 ** (attempt - 1)))

        print(f"[LLMJudge] Giving up after {total_attempts} attempts; returning score {API_ERROR_SCORE}.")
        return None

    # Given the model inputs and outputs, the LLM judge returns a numeric score
    def score_generic(
        self,
        text_input: str,
        text_output: str,
        llm_response_type: type[LLMResponse],
        image_input: Image.Image | None = None,
        image_output: Image.Image | None = None,
        verbose: bool = False,
    ) -> JudgeResponse:
        contents = self.construct_contents(text_input, text_output, image_input, image_output)

        if verbose:
            print(f"[VERBOSE] The content that will be sent to the GenAI model ({self.model_name}): {contents}")

        parsed_response = self._generate_with_retries(contents, llm_response_type, verbose)
        if parsed_response is None:
            return JudgeResponse(score=API_ERROR_SCORE, reasoning=API_ERROR_REASONING)

        if verbose:
            print(f"[VERBOSE] Reasoning: {parsed_response.reasoning}")

        # Re-constructing the LLM response into one for the user
        response = JudgeResponse(
            score=parsed_response.score,
            reasoning=parsed_response.reasoning,
        )

        return response

    def score_bool(
        self,
        text_input: str,
        text_output: str,
        image_input: Image.Image | None = None,
        image_output: Image.Image | None = None,
        verbose: bool = False,
    ) -> JudgeResponse:
        return self.score_generic(
            text_input,
            text_output,
            llm_response_type=LLMResponseBool,
            image_input=image_input,
            image_output=image_output,
            verbose=verbose,
        )

    def score_numeric(
        self,
        text_input: str,
        text_output: str,
        image_input: Image.Image | None = None,
        image_output: Image.Image | None = None,
        verbose: bool = False,
    ) -> JudgeResponse:
        return self.score_generic(
            text_input,
            text_output,
            llm_response_type=LLMResponseNumeric,
            image_input=image_input,
            image_output=image_output,
            verbose=verbose,
        )