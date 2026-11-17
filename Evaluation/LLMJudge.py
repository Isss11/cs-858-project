from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field
from .Evaluator import Evaluator
from abc import ABC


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

class LLMJudge(Evaluator, ABC):
    def __init__(self, instructions):
        self.client: genai.Client = genai.Client()
        self.model_name: str = "gemini-3.5-flash-lite"
        self.instructions: str = instructions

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

    # Given the model inputs and outputs, the LLM judge returns a numeric score
    def score_generic(
        self,
        text_input: str,
        text_output: str,
        llm_response_type: type[LLMResponse],
        image_input: Image.Image | None = None,
        image_output: Image.Image | None = None,
        verbose: bool = False,
    ) -> bool | float:
        contents = self.construct_contents(text_input, text_output, image_input, image_output)
        
        if verbose:
            print(f"[VERBOSE] The content that will be sent to the GenAI model ({self.model_name}): {contents}")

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

        parsed_response = llm_response_type.model_validate(res.parsed)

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