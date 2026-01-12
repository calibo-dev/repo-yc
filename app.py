# app.py
from __future__ import annotations

from typing import Optional, Dict, Any, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from crewai import Agent, Task, Crew, Process, LLM


def p(*parts: str) -> str:
    return "/" + "/".join(s.strip("/") for s in parts if s and s != "/")


class Settings(BaseSettings):
    CONTEXT_PATH: str = "/"
    ALLOW_ORIGINS: str = "*"

    TEMPLATE_NAME: str = "CrewAI Generic Router Template"
    TEMPLATE_DESCRIPTION: str = (
        "A generic multi-agent CrewAI template with a Router agent. "
        "The router decides the execution path (direct answer, plan+execute, or clarify). "
        "Stateless, no tools, no RAG."
    )

    LLM_PROVIDER: str = "ollama"
    LLM_MODEL: str = "ollama/llama3.2"
    LLM_BASE_URL: Optional[str] = "http://localhost:11434"
    LLM_API_KEY: Optional[str] = ""

    TEMPERATURE: float = 0.3
    MAX_TOKENS: int = 500

    SYSTEM_PROMPT: str = "You are a helpful AI assistant. Be concise, clear, and professional."

    ROUTER_ROLE: str = "Router"
    ROUTER_GOAL: str = (
        "Classify the user's request into one of: "
        "direct_answer, plan_execute_review, clarify."
    )

    PLANNER_ROLE: str = "Planner"
    PLANNER_GOAL: str = "Create a short plan to solve the user's request."

    EXECUTOR_ROLE: str = "Executor"
    EXECUTOR_GOAL: str = "Produce the best possible answer."

    REVIEWER_ROLE: str = "Reviewer"
    REVIEWER_GOAL: str = "Review and improve the answer for clarity and correctness."

    model_config = SettingsConfigDict(env_file=".env")

    def cors_origins(self) -> List[str]:
        v = (self.ALLOW_ORIGINS or "*").strip()
        return ["*"] if v in ("*", "") else [o.strip() for o in v.split(",")]

    def norm_context_path(self) -> str:
        cp = (self.CONTEXT_PATH or "/").strip()
        return cp.rstrip("/") if cp != "/" else "/"


settings = Settings()
context_path = settings.norm_context_path()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    response: str


def build_llm() -> LLM:
    kwargs: Dict[str, Any] = {
        "model": settings.LLM_MODEL,
        "temperature": settings.TEMPERATURE,
        "max_tokens": settings.MAX_TOKENS,
    }
    if settings.LLM_BASE_URL:
        kwargs["base_url"] = settings.LLM_BASE_URL
    if settings.LLM_API_KEY:
        kwargs["api_key"] = settings.LLM_API_KEY
    return LLM(**kwargs)


@app.get(p(context_path, "health"))
async def health():
    return {"status": "ok"}


@app.get(p(context_path, "config"))
async def config():
    return {"provider": settings.LLM_PROVIDER, "model": settings.LLM_MODEL}


@app.get(p(context_path, "template"))
async def template():
    return {
        "name": settings.TEMPLATE_NAME,
        "description": settings.TEMPLATE_DESCRIPTION,
        "agents": [
            {"id": "router", "purpose": "Decides execution path"},
            {"id": "planner", "purpose": "Creates a plan if needed"},
            {"id": "executor", "purpose": "Produces the answer"},
            {"id": "reviewer", "purpose": "Improves the final answer"},
        ],
    }


@app.get(p(context_path))
async def root():
    return FileResponse("static/index.html")


@app.post(p(context_path, "chat"), response_model=ChatResponse)
async def chat(req: ChatRequest):
    llm = build_llm()
    user_message = req.message.strip()

    router = Agent(
        role=settings.ROUTER_ROLE,
        goal=settings.ROUTER_GOAL,
        backstory=settings.SYSTEM_PROMPT,
        llm=llm,
        verbose=False,
    )

    planner = Agent(
        role=settings.PLANNER_ROLE,
        goal=settings.PLANNER_GOAL,
        backstory=settings.SYSTEM_PROMPT,
        llm=llm,
        verbose=False,
    )

    executor = Agent(
        role=settings.EXECUTOR_ROLE,
        goal=settings.EXECUTOR_GOAL,
        backstory=settings.SYSTEM_PROMPT,
        llm=llm,
        verbose=False,
    )

    reviewer = Agent(
        role=settings.REVIEWER_ROLE,
        goal=settings.REVIEWER_GOAL,
        backstory=settings.SYSTEM_PROMPT,
        llm=llm,
        verbose=False,
    )

    route_task = Task(
        description=(
            "Classify the user request into exactly one label:\n"
            "- direct_answer\n"
            "- plan_execute_review\n"
            "- clarify\n\n"
            f"User request:\n{user_message}"
        ),
        expected_output="One label only.",
        agent=router,
    )

    direct_task = Task(
        description=user_message,
        expected_output="A clear helpful answer.",
        agent=executor,
        context=[route_task],
    )

    plan_task = Task(
        description=f"Create a short plan for:\n{user_message}",
        expected_output="A bullet plan.",
        agent=planner,
        context=[route_task],
    )

    execute_task = Task(
        description=f"Execute the plan to answer:\n{user_message}",
        expected_output="A helpful answer.",
        agent=executor,
        context=[plan_task],
    )

    review_task = Task(
        description="Improve the answer for clarity and correctness.",
        expected_output="Final improved answer.",
        agent=reviewer,
        context=[execute_task],
    )

    crew = Crew(
        agents=[router, planner, executor, reviewer],
        tasks=[route_task, direct_task, plan_task, execute_task, review_task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff()
    return ChatResponse(response=str(result).strip())


app.mount(p(context_path, "static"), StaticFiles(directory="static"), name="static")
