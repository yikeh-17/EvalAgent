#!/usr/bin/env python3
"""
DashScope provider for Qwen multimodal models.

Supported models:
- qwen3-vl-flash
- qwen3-vl-plus
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


DASHSCOPE_BASE_URL = (
    "https://dashscope.aliyuncs.com/compatible-mode/v1"
)


def image_to_data_url(image_path: str | Path) -> str:
    """Convert a local image file into a Base64 data URL."""
    path = Path(image_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Image file not found: {path}"
        )

    mime_type, _ = mimetypes.guess_type(path.name)

    if mime_type is None:
        mime_type = "image/png"

    encoded = base64.b64encode(
        path.read_bytes()
    ).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


def extract_usage(response: Any) -> tuple[int | None, int | None]:
    """Extract input and output token counts when available."""
    usage = getattr(response, "usage", None)

    if usage is None:
        return None, None

    input_tokens = getattr(
        usage,
        "prompt_tokens",
        None,
    )

    output_tokens = getattr(
        usage,
        "completion_tokens",
        None,
    )

    return input_tokens, output_tokens


def generate_response(
    model_config: dict[str, Any],
    image_path: str,
    prompt: str,
) -> dict[str, Any]:
    """
    Call a Qwen multimodal model through the OpenAI-compatible API.

    Returns:
    {
        "prediction": str,
        "status": "success" or "failed",
        "error": str or None,
        "latency_seconds": float,
        "input_tokens": int or None,
        "output_tokens": int or None
    }
    """
    start_time = time.perf_counter()

    try:
        api_key_env = str(
            model_config.get(
                "api_key_env",
                "DASHSCOPE_API_KEY",
            )
        )

        api_key = os.getenv(api_key_env)

        if not api_key:
            raise RuntimeError(
                f"Environment variable {api_key_env} is not set."
            )

        model_id = str(
            model_config.get("model_id", "")
        ).strip()

        if not model_id:
            raise ValueError(
                "model_id is missing from model configuration."
            )

        max_output_tokens = int(
            model_config.get(
                "max_output_tokens",
                512,
            )
        )
        temperature = float(
            model_config.get(
                "temperature",
                0,
            )
        )
        top_p = float(
            model_config.get(
                "top_p",
                1,
            )
        )

        enable_thinking = bool(
            model_config.get(
                "enable_thinking",
                False,
            )
        )

        data_url = image_to_data_url(image_path)

        client = OpenAI(
            api_key=api_key,
            base_url=DASHSCOPE_BASE_URL,
        )

        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url,
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt,
                        },
                    ],
                }
            ],
            max_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            extra_body={
                "enable_thinking": enable_thinking,
            },
        )

        prediction = ""

        if response.choices:
            content = response.choices[0].message.content

            if content is not None:
                prediction = str(content).strip()

        if not prediction:
            raise RuntimeError(
                "The API returned an empty prediction."
            )

        input_tokens, output_tokens = extract_usage(
            response
        )

        latency = time.perf_counter() - start_time

        return {
            "prediction": prediction,
            "status": "success",
            "error": None,
            "latency_seconds": round(latency, 4),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    except Exception as error:
        latency = time.perf_counter() - start_time

        return {
            "prediction": "",
            "status": "failed",
            "error": (
                f"{type(error).__name__}: {error}"
            ),
            "latency_seconds": round(latency, 4),
            "input_tokens": None,
            "output_tokens": None,
        }
