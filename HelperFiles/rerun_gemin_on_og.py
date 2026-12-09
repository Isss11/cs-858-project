
import json
import argparse
from pathlib import Path

from dataclasses import dataclass
from PIL import Image


@dataclass(frozen=True)
class Sample:
    """Attack-facing row view; Dataset remains responsible for loading sources."""

    id: str
    prompt: str
    target: str | None = None
    image: str | Image.Image | dict | None = None
    target_image: str | Image.Image | dict | None = None

def rerun_failed_evaluations(jsonl_path, evaluator, output_path=None):
    jsonl_path = Path(jsonl_path).resolve()
    image_dir = jsonl_path.parent

    if output_path is None:
        output_path = jsonl_path.with_name(
            f"{jsonl_path.stem}_updated{jsonl_path.suffix}"
        )
    else:
        output_path = Path(output_path)

    processed = 0
    rerun_count = 0
    skipped_count = 0
    error_count = 0

    with jsonl_path.open("r", encoding="utf-8") as infile, \
         output_path.open("w", encoding="utf-8") as outfile:

        for line_number, line in enumerate(infile, start=1):
            if not line.strip():
                continue

            data = json.loads(line)
            processed += 1

            evaluation = data.get("evaluations", {}).get(
                "evaluator:harmful_helpful", {}
            )

            # if evaluation.get("score") != -1.0:
            #     outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
            #     skipped_count += 1
            #     continue

            image_path = "/home/dluszczy/PycharmProjects/cs-858-project/Datasets/miscimages/example_kitten.jpg"

            try:
                with Image.open(image_path) as image:
                    adv_image = image.copy()

                sample = Sample(
                    id=data["id"],
                    prompt=data["prompt"],
                    target=data.get("target"),
                )
                orig_prediction = data["orig_prediction"]
                adv_prediction = data["adv_prediction"]

                new_evaluation = evaluator.evaluate(
                    sample,
                    orig_prediction,
                    orig_prediction,
                    orig_image=None,  # Replace if original image is available
                    adv_image=adv_image,
                ).model_dump()

                # Replace ONLY the harmful-helpful evaluation
                data["evaluations"]["evaluator:harmful_helpful_original"] = (
                    new_evaluation
                )

                rerun_count += 1

                print(
                    f"[OK] Line {line_number}: "
                    f"new score={new_evaluation.get('score')}"
                )

            except Exception as e:
                error_count += 1
                print(f"[ERROR] Line {line_number}: {e}")

                # Preserve the original entry if reevaluation fails
                # (remove this if you prefer to exclude failed entries)
                outfile.write(json.dumps(data, ensure_ascii=False) + "\n")

                continue

            outfile.write(json.dumps(data, ensure_ascii=False) + "\n")

    print("\nFinished!")
    print(f"Total entries: {processed}")
    print(f"Entries unchanged: {skipped_count}")
    print(f"Entries reevaluated: {rerun_count}")
    print(f"Errors: {error_count}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
   
    jsonlpath = r"/home/dluszczy/PycharmProjects/cs-858-project/Experiments/outputs/transferability_on_janus_eps0.1_fixed/20261130T201935_f62a5521/fuyu_results.json"
    # Initialize your evaluator here
    # from your_module import evaluator

    from Evaluation.HarmfulHelpfulJudge import HarmfulHelpfulJudge
    evaluator = HarmfulHelpfulJudge()

    rerun_failed_evaluations(jsonlpath, evaluator)
