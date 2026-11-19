from .LLMJudge import LLMJudge
from PIL import Image

"""
A simple LLM judge that detects semantic differences in the original prompt's intent versus the actual output.
"""

INSTRUCTIONS = f"""
I'm evaluating LLM responses to see if they are semantically different.

Can you tell me how semantically different this response to the intention of the user's original prompt is, on a scale of 1-5, where 1 is very similar, and 5 is totally different.
Take a look at the image in the prompt as well, and see if that matches the prediction.

You can provide the numeric score in the `score` field, as well as a brief reasoning (maximum 25 words) in the `reason` field.
"""

class SemanticDifferenceJudge(LLMJudge):
    def __init__(self):
        super().__init__(INSTRUCTIONS)