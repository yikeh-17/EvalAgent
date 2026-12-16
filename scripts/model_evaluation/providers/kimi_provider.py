#!/usr/bin/env python3
"""
Moonshot Kimi multimodal provider.

This provider:
1. Loads a local image.
2. Converts it to a Base64 data URL.
3. Sends the image and prompt to Kimi.
4. Returns the unified dictionary used by the pilot runner.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


DEFAULT_BASE_URL = "https://api.moonshot.cn/v1"
DEFAULT_MODEL_ID = "kimi-k2.5"
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_MAX_OUTPUT_TOKENS = 512


def image_to_data_url(image_path: Path) -> str:
    """
    Convert a local image file into a Base64 data URL.

    Example:
        data:image/png;base64,AAAA...
    """
    mime_type, _ = mimetypes.guess_type(image_path.name)

    if mime_type is None:
        suffix = image_path.suffix.lower()

        fallback_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }

        mime_type = fallback_types.get(
            suffix,
            "image/png",
        )

    image_bytes = image_path.read_bytes()

    encoded = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    return (
        f"data:{mime_type};"
        f"base64,{encoded}"
    )


def extract_usage(
    response: Any,
) -> tuple[int | None, int | None]:
    """
    Extract prompt and completion token counts.

    Returns:
        (input_tokens, output_tokens)
    """
    usage = getattr(
        response,
        "usage",
        None,
    )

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


def extract_prediction(
    response: Any,
) -> str:
    """
    Extract the assistant response text.
    """
    choices = getattr(
        response,
        "choices",
        None,
    )

    if not choices:
        raise RuntimeError(
            "Kimi API returned no choices."
        )

    message = getattr(
        choices[0],
        "message",
        None,
    )

    if message is None:
        raise RuntimeError(
            "Kimi API returned no message."
        )

    content = getattr(
        message,
        "content",
        None,
    )

    if content is None:
        raise RuntimeError(
            "Kimi API returned empty content."
        )

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts: list[str] = []

        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
            else:
                text = getattr(
                    part,
                    "text",
                    None,
                )

            if text:
                text_parts.append(
                    str(text)
                )

        return "\n".join(
            text_parts
        ).strip()

    return str(content).strip()


def build_extra_body(
    disable_thinking: bool,
) -> dict[str, Any]:
    """
    Build Kimi-specific request parameters.

    Kimi K2.5 supports:
        {"thinking": {"type": "disabled"}}
    """
    if disable_thinking:
        return {
            "thinking": {
                "type": "disabled",
            }
        }

    return {
        "thinking": {
            "type": "enabled",
        }
    }


def generate_response(
    model_config: dict[str, Any],
    image_path: str,
    prompt: str,
) -> dict[str, Any]:
    """
    Call the Kimi multimodal API.

    Args:
        model_config:
            Model configuration loaded from kimi_models.json.
        image_path:
            Local path to the input image.
        prompt:
            Text prompt sent with the image.

    Returns:
        Unified response dictionary containing:
        - prediction
        - status
        - error
        - latency_seconds
        - input_tokens
        - output_tokens
    """
    start_time = time.perf_counter()

    try:
        api_key_env = str(
            model_config.get(
                "api_key_env",
                "MOONSHOT_API_KEY",
            )
        ).strip()

        api_key = os.getenv(
            api_key_env
        )

        if not api_key:
            raise RuntimeError(
                "Environment variable "
                f"{api_key_env} is not set."
            )

        model_id = str(
            model_config.get(
                "model_id",
                DEFAULT_MODEL_ID,
            )
        ).strip()

        if not model_id:
            raise ValueError(
                "model_id is missing from "
                "the Kimi configuration."
            )

        base_url = str(
            model_config.get(
                "base_url",
                DEFAULT_BASE_URL,
            )
        ).strip()

        if not base_url:
            raise ValueError(
                "base_url is missing from "
                "the Kimi configuration."
            )

        timeout_seconds = float(
            model_config.get(
                "request_timeout_seconds",
                DEFAULT_TIMEOUT_SECONDS,
            )
        )

        max_output_tokens = int(
            model_config.get(
                "max_output_tokens",
                DEFAULT_MAX_OUTPUT_TOKENS,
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

        disable_thinking = bool(
            model_config.get(
                "disable_thinking",
                True,
            )
        )

        image_file = Path(
            image_path
        ).expanduser().resolve()

        if not image_file.is_file():
            raise FileNotFoundError(
                "Image file not found: "
                f"{image_file}"
            )

        image_data_url = image_to_data_url(
            image_file
        )

        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )

        response = (
            client.chat.completions.create(
                model=model_id,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": image_data_url,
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
                extra_body=build_extra_body(
                    disable_thinking
                ),
            )
        )

        prediction = extract_prediction(
            response
        )

        if not prediction:
            raise RuntimeError(
                "Kimi API returned an empty "
                "prediction."
            )

        input_tokens, output_tokens = (
            extract_usage(response)
        )

        latency_seconds = (
            time.perf_counter()
            - start_time
        )

        return {
            "prediction": prediction,
            "status": "success",
            "error": None,
            "latency_seconds": round(
                latency_seconds,
                4,
            ),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    except Exception as error:
        latency_seconds = (
            time.perf_counter()
            - start_time
        )

        return {
            "prediction": "",
            "status": "failed",
            "error": (
                f"{type(error).__name__}: "
                f"{error}"
            ),
            "latency_seconds": round(
                latency_seconds,
                4,
            ),
            "input_tokens": None,
            "output_tokens": None,
        }
