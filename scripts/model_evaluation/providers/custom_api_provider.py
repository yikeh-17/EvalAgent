#!/usr/bin/env python3
"""
Custom OpenAI-compatible multimodal provider.

Use this provider when a user wants EvalAgent to evaluate a model exposed by
an OpenAI-compatible chat completions API. The API must support image_url + text
content in chat messages.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


def image_to_data_url(image_path: str | Path) -> str:
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type is None:
        mime_type = "image/png"

    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def extract_usage(response: Any) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None
    return getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)


def generate_response(model_config: dict[str, Any], image_path: str, prompt: str) -> dict[str, Any]:
    start_time = time.perf_counter()

    try:
        api_key_env = str(model_config.get("api_key_env", "CUSTOM_API_KEY"))
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Environment variable {api_key_env} is not set.")

        base_url = str(model_config.get("base_url") or os.getenv("CUSTOM_API_BASE_URL", "")).strip()
        if not base_url:
            raise ValueError("base_url is missing. Set it in config or CUSTOM_API_BASE_URL.")

        model_id = str(model_config.get("model_id", "")).strip()
        if not model_id:
            raise ValueError("model_id is missing from model configuration.")

        max_output_tokens = int(model_config.get("max_output_tokens", 512))
        temperature = float(model_config.get("temperature", 0))
        top_p = float(model_config.get("top_p", 1))
        timeout = float(model_config.get("timeout", 180))
        extra_body = model_config.get("extra_body")
        data_url = image_to_data_url(image_path)

        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        request: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": max_output_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if isinstance(extra_body, dict) and extra_body:
            request["extra_body"] = extra_body

        response = client.chat.completions.create(**request)
        prediction = ""
        if response.choices:
            content = response.choices[0].message.content
            if content is not None:
                prediction = str(content).strip()

        if not prediction:
            raise RuntimeError("The API returned an empty prediction.")

        input_tokens, output_tokens = extract_usage(response)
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
            "error": f"{type(error).__name__}: {error}",
            "latency_seconds": round(latency, 4),
            "input_tokens": None,
            "output_tokens": None,
        }
