import os

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
from crewai import LLM
from latest_ai_development.secrets_manager import SecretsManager

# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators

secrets_manager = SecretsManager()

@CrewBase
class LatestAiDevelopment():
    """LatestAiDevelopment crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools

    # Code for defining your LLM(s) goes here.
    # LLM provider selection based on PROVIDER environment variable
    # If PROVIDER=OPENAI, use OpenAI GPT-4.1-mini (requires OPENAI_API_KEY)
    # If PROVIDER=OLLAMA or not set, use Ollama with llama3.2
    provider = os.getenv("PROVIDER", "OLLAMA").upper()
    
    if provider == "OPENAI":
        openai_api_key_secret = os.getenv("OPENAI_API_KEY_SECRET")
        openai_api_key = secrets_manager.get_secret(openai_api_key_secret)

        if not openai_api_key:
            raise ValueError("PROVIDER is set to OPENAI but OPENAI_API_KEY_SECRET environment variable is not set, which is mandatory for getting the OPENAI API KEY.")
        
        # Use OpenAI configuration
        llm = LLM(
            model="gpt-4.1-mini",
            api_key=openai_api_key,
            temperature=0.7
        )
    elif provider == "GEMINIAI":
        gemini_api_key_secret = os.getenv("GEMINI_API_KEY_SECRET")
        gemini_api_key = secrets_manager.get_secret(gemini_api_key_secret)

        if not gemini_api_key:
            raise ValueError("PROVIDER is set to GEMINI but GEMINI_API_KEY_SECRET environment variable is not set, which is mandatory for getting the GEMINI API KEY.")
        
        # Use OpenAI configuration
        llm = LLM(
            model="gemini/gemini-2.5-flash",
            api_key=gemini_api_key,
            temperature=0.7
        )
    else:
        # Use Ollama configuration (default)
        llm = LLM(
            model="ollama/llama3.2",
            base_url=os.getenv("OLLAMA_BASE_URL"),
            temperature=0.7
        )

    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['researcher'], # type: ignore[index]
            verbose=True,
            llm=self.llm

        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['reporting_analyst'], # type: ignore[index]
            verbose=True,
            llm=self.llm
        )

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task
    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config['research_task'], # type: ignore[index]
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config['reporting_task'], # type: ignore[index]
            output_file='/data/report.md'
        )

    @crew
    def crew(self) -> Crew:
        """Creates the LatestAiDevelopment crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=self.tasks, # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )
