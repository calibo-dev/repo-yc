#!/usr/bin/env python
import logging
import os
import sys
import warnings
from contextlib import asynccontextmanager
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from latest_ai_development.secrets_manager import SecretsManager

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")
logger = logging.getLogger("uvicorn.error")

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.
# Replace with inputs you want to test with, it will automatically
# interpolate any tasks and agents information

def get_tracing_backend() -> str:
    """Return the normalized tracing backend name."""
    value = os.getenv("TRACING_BACKEND", "CREWAI")
    return value.strip().upper() or "CREWAI"


def _resolve_langsmith_api_key() -> str | None:
    api_key = os.getenv("LANGSMITH_API_KEY")
    if api_key:
        return api_key

    secret_name = os.getenv("LANGSMITH_API_KEY_SECRET")
    if not secret_name:
        return None

    return SecretsManager().get_secret(secret_name)


def initialize_langsmith_tracing() -> None:
    if get_tracing_backend() != "LANGSMITH":
        return

    try:
        # Disable CrewAI's anonymous telemetry when LangSmith is the selected backend.
        os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"

        api_key = _resolve_langsmith_api_key()
        if not api_key:
            raise ValueError(
                "TRACING_BACKEND is LANGSMITH but LANGSMITH_API_KEY or "
                "LANGSMITH_API_KEY_SECRET is not configured."
            )

        os.environ["LANGSMITH_API_KEY"] = api_key

        from langsmith.integrations.otel import OtelSpanProcessor
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.trace import ProxyTracerProvider
        from openinference.instrumentation.openai import OpenAIInstrumentor

        tracer_provider = trace.get_tracer_provider()
        if isinstance(tracer_provider, ProxyTracerProvider):
            tracer_provider = TracerProvider()
            trace.set_tracer_provider(tracer_provider)

        tracer_provider.add_span_processor(
            OtelSpanProcessor(api_key=api_key, project=os.getenv("LANGSMITH_PROJECT"))
        )

        openai_instrumentor = OpenAIInstrumentor()
        if not openai_instrumentor.is_instrumented_by_opentelemetry:
            openai_instrumentor.instrument()

        logger.info(
            "LangSmith tracing enabled | project=%s",
            os.getenv("LANGSMITH_PROJECT") or "not set",
        )
    except Exception as e:
        os.environ["TRACING_BACKEND"] = "CREWAI"
        logger.warning(
            "LangSmith tracing initialization failed; falling back to CrewAI tracing | error=%s",
            e,
        )


def _normalize_context(raw_context: str | None) -> str:
    """Return a stable path prefix like '/testing' or ''."""
    if not raw_context:
        return ""

    normalized = raw_context.strip()
    if not normalized or normalized == "/":
        return ""

    normalized = "/" + normalized.strip("/")
    return normalized


CONTEXT_PATH = _normalize_context(os.getenv("CONTEXT"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_langsmith_tracing()
    yield


# `root_path` helps when the app is mounted behind a reverse proxy.
# The extra prefixed routes below keep direct uvicorn access working too.
app = FastAPI(root_path=CONTEXT_PATH, lifespan=lifespan)


@app.get("/health")
async def health_check():
    """Health check endpoint for Docker health checks"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}



class TopicRequest(BaseModel):
    topic: str

class TopicResponse(BaseModel):
    result: str


def run():
    """
    Run the crew.
    """
    inputs = {
        'topic': 'Clawdbot',
        'current_year': str(datetime.now().year)
    }
    initialize_langsmith_tracing()
    from latest_ai_development.crew import LatestAiDevelopment

    try:
        LatestAiDevelopment().crew().kickoff(inputs=inputs)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}")


def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {
        "topic": "Clawdbot",
        'current_year': str(datetime.now().year)
    }
    initialize_langsmith_tracing()
    from latest_ai_development.crew import LatestAiDevelopment

    try:
        LatestAiDevelopment().crew().train(n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")

def replay():
    """
    Replay the crew execution from a specific task.
    """
    initialize_langsmith_tracing()
    from latest_ai_development.crew import LatestAiDevelopment

    try:
        LatestAiDevelopment().crew().replay(task_id=sys.argv[1])

    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")

def test():
    """
    Test the crew execution and returns the results.
    """
    inputs = {
        "topic": "AI LLMs",
        "current_year": str(datetime.now().year)
    }
    initialize_langsmith_tracing()
    from latest_ai_development.crew import LatestAiDevelopment

    try:
        LatestAiDevelopment().crew().test(n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")

def run_with_trigger():
    """
    Run the crew with trigger payload.
    """
    import json

    if len(sys.argv) < 2:
        raise Exception("No trigger payload provided. Please provide JSON payload as argument.")

    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument")

    inputs = {
        "crewai_trigger_payload": trigger_payload,
        "topic": "",
        "current_year": ""
    }
    initialize_langsmith_tracing()
    from latest_ai_development.crew import LatestAiDevelopment

    try:
        result = LatestAiDevelopment().crew().kickoff(inputs=inputs)
        return result
    except Exception as e:
        raise Exception(f"An error occurred while running the crew with trigger: {e}")


@app.post("/ask")
async def ask(request: TopicRequest):
    inputs = {
        "topic": request.topic,
        "current_year": str(datetime.now().year)
    }
    from latest_ai_development.crew import LatestAiDevelopment

    try:
        result = LatestAiDevelopment().crew().kickoff(inputs=inputs)
        return {"result": result}
    except Exception as e:
        return {"error": f"An error occurred while running the crew: {e}"}


if CONTEXT_PATH:
    app.add_api_route(
        f"{CONTEXT_PATH}/health",
        health_check,
        methods=["GET"],
        include_in_schema=False,
    )
    app.add_api_route(
        f"{CONTEXT_PATH}/ask",
        ask,
        methods=["POST"],
        include_in_schema=False,
    )

if __name__ == "__main__":
    uvicorn.run("latest_ai_development.main:app", host="0.0.0.0", port=int(os.getenv("PORT",8080)))
