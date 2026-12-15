import base64
import json
import mimetypes
import os
import time
from pathlib import Path

from google import genai


REPO_ROOT = Path(__file__).resolve().parents[2]

IMAGE_ROOT = Path(
    os.environ.get(
        "FOLLICLE_SOURCE_IMAGES",
        REPO_ROOT.parent / "images",
    )
)

OUTPUT_DIR = Path(
    os.environ.get(
        "FOLLICLE_GEMINI_OUTPUTS",
        REPO_ROOT / "gemini_outputs_rerun",
    )
)

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

PROMPT = """
Analyze this ovarian ultrasound image.

Identify visible ovarian follicles.

Return only follicles that you can localize visually.

For each follicle provide:
- box_2d as [ymin, xmin, ymax, xmax]
- coordinates normalized to the range 0-1000
- confidence as one of: high, medium, low

Do not include explanations or additional fields.
If no follicle is visible, return an empty follicles list.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "follicles": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "box_2d": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                },
                "required": ["box_2d", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["follicles"],
    "additionalProperties": False,
}


def collect_images(root: Path):
    extensions = {".jpg", ".jpeg", ".png"}

    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )


def image_part(path: Path):
    mime_type, _ = mimetypes.guess_type(path.name)
    mime_type = mime_type or "image/jpeg"

    data = base64.b64encode(path.read_bytes()).decode("utf-8")

    return {
        "type": "image",
        "data": data,
        "mime_type": mime_type,
    }


def validate_result(result):
    follicles = result.get("follicles")

    if not isinstance(follicles, list):
        raise ValueError("Missing or invalid follicles list")

    for follicle in follicles:
        box = follicle["box_2d"]

        if len(box) != 4:
            raise ValueError(f"Invalid box: {box}")

        if not all(isinstance(v, int) for v in box):
            raise ValueError(f"Non-integer box: {box}")

        if not all(0 <= v <= 1000 for v in box):
            raise ValueError(f"Box outside 0-1000: {box}")

        ymin, xmin, ymax, xmax = box

        if ymin >= ymax or xmin >= xmax:
            raise ValueError(f"Invalid box ordering: {box}")

    return result


def main():
    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "gemini_annotation_all.json"
    failure_path = OUTPUT_DIR / "failures.json"

    client = genai.Client()

    images = collect_images(IMAGE_ROOT)

    print("Image root:", IMAGE_ROOT)
    print("Output:", output_path)
    print("Model:", MODEL)
    print("Images found:", len(images))

    results = {}
    failures = {}

    # Resume if interrupted
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            results = json.load(f)
        print("Existing completed images:", len(results))

    for i, image_path in enumerate(images, start=1):
        name = image_path.name

        if name in results:
            print(f"[{i}/{len(images)}] SKIP {name}")
            continue

        print(f"[{i}/{len(images)}] {name}")

        success = False

        for attempt in range(1, 4):
            try:
                interaction = client.interactions.create(
                    model=MODEL,
                    input=[
                        {"type": "text", "text": PROMPT},
                        image_part(image_path),
                    ],
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": SCHEMA,
                    },
                )

                parsed = json.loads(interaction.output_text)
                parsed = validate_result(parsed)

                results[name] = parsed

                with output_path.open("w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)

                success = True
                break

            except Exception as e:
                print(f"  Attempt {attempt}/3 failed: {e}")

                if attempt < 3:
                    time.sleep(2 ** attempt)

        if not success:
            failures[name] = "Failed after 3 attempts"

            with failure_path.open("w", encoding="utf-8") as f:
                json.dump(failures, f, indent=2, ensure_ascii=False)

    print()
    print("Finished.")
    print("Successful:", len(results))
    print("Failed:", len(failures))


if __name__ == "__main__":
    main()