"""IBM watsonx.ai configuration for DineIQ."""

import os
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")


@lru_cache(maxsize=2)
def model_for(kind):

    from ibm_watsonx_ai import Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference

    required = [
        "WATSONX_APIKEY",
        "WATSONX_PROJECT_ID",
        f"WATSONX_{kind}_MODEL"
    ]

    missing = [
        key for key in required
        if not os.getenv(key, "").strip()
    ]

    if missing:
        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing)
        )

    credentials = Credentials(
        url=os.getenv(
            "WATSONX_URL",
            "https://us-south.ml.cloud.ibm.com"
        ),
        api_key=os.environ["WATSONX_APIKEY"]
    )

    return ModelInference(
        model_id=os.environ[f"WATSONX_{kind}_MODEL"],
        credentials=credentials,
        project_id=os.environ["WATSONX_PROJECT_ID"]
    )


def llm_model(system_prompt, user_prompt):

    model = model_for("TEXT")

    response = model.chat(
        messages=[
            {
                "role": "system",
                "content": str(system_prompt)
            },
            {
                "role": "user",
                "content": str(user_prompt)
            }
        ],
        params={
            "temperature": 0,
            "max_tokens": 1500
        }
    )

    return response["choices"][0]["message"]["content"]
