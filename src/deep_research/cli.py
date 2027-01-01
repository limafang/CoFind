"""Run a single CoFind task with user-supplied services and inputs."""

import argparse
import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from .config import WorkflowConfig
from .graph.llm import LLMProjector
from .llm.audited import AuditedModel
from .llm.client import LLMClient
from .llm.effort_policy import coupled_action_efforts
from .recorder import RunRecorder
from .researcher.session import SessionResearcher
from .three_action_workflow import ThreeActionWorkflow
from .user.gaussian_model import GaussianUserModel
from .user.question_composer import LLMQuestionRole
from .user.simulator import LLMUserSimulator
from .user.terminal import TerminalUserChannel
from .utils.logging import CompositeObserver, ConsoleObserver, JsonlObserver
from .writer.staged import StagedPiWriter


@dataclass
class ReportBackend:
    """Read evidence from the research session, then draft in a fresh tool-free call."""

    session_file: Path
    client: LLMClient

    def run(self, prompt, **kwargs):
        return self.client.run(prompt)


def main():
    parser = argparse.ArgumentParser(
        description="CoFind interactive research. Uses Pi with web_search and web_read.",
        epilog="Set LLM_MODEL_NAME, LLM_BASE_URL and LLM_API_KEY for a chat completions API. "
        "Configure Pi separately with your research model and web tools. "
        "Inputs are sent to the configured services. The local output includes private traces.",
    )
    parser.add_argument("query", help="Research question")
    parser.add_argument("--context", default="", help="Public information for the researcher")
    parser.add_argument(
        "--persona-file",
        type=Path,
        help="Optional local JSON for a simulated user "
        "with public_context, private_preferences and initial_clarity",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="Model settings file")
    parser.add_argument(
        "--writer-env-file", type=Path, help="Optional separate report model settings"
    )
    parser.add_argument("--pi", default="pi", help="Pi executable or web-enabled wrapper")
    parser.add_argument("--provider", default="deepseek", help="Research provider configured in Pi")
    parser.add_argument("--researcher-model", default="deepseek-v4-flash")
    parser.add_argument("--max-rounds", type=int, default=12, help="Shared Ask and Research budget")
    parser.add_argument(
        "--output-dir", type=Path, help="New private directory (default reports/<run-id>)"
    )
    args = parser.parse_args()
    if args.max_rounds < 1:
        parser.error("--max-rounds must be positive")
    if not shutil.which(args.pi):
        parser.error("Install Pi with web_search and web_read or specify --pi")
    directory = args.output_dir or Path("reports") / uuid4().hex
    session = directory / "research-session.jsonl"
    observer = CompositeObserver(ConsoleObserver())
    try:
        client = LLMClient.from_env(args.env_file, observer=observer)
        writer_client = (
            LLMClient.from_env(args.writer_env_file, observer=observer, use_environ=False)
            if args.writer_env_file
            else replace(client)
        )
        context = args.context
        channel = TerminalUserChannel()
        if args.persona_file:
            persona = json.loads(args.persona_file.read_text(encoding="utf-8"))
            if not isinstance(persona, dict):
                parser.error("Expected a JSON object for the simulated user")
            simulator = AuditedModel(replace(client), directory / "simulator.private.jsonl")
            channel = LLMUserSimulator(persona, simulator, task=args.query)
            context = context or persona["public_context"]
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    except (ValueError, OSError, TypeError) as error:
        parser.error(str(error))

    observer.observers += (JsonlObserver(directory / "events.jsonl"),)
    if client.model.startswith("deepseek-v4"):
        client.thinking = True
        client.reasoning_effort = "low"
        client.action_efforts = coupled_action_efforts(report_effort="high")
        client.action_efforts["plan_graph.impact"] = "none"
    model = AuditedModel(client, directory / "model-calls.jsonl")
    threshold = 0.12
    actions = GaussianUserModel(
        model,
        particle_count=6,
        workers=4,
        rule_voi_agg="noisy_or",
        factor_batch_threshold=threshold,
        rule_rho_min=0.0,
    )
    user = LLMQuestionRole(actions, channel=channel, observer=observer)
    researcher = SessionResearcher(
        executable=args.pi,
        provider=args.provider,
        model=args.researcher_model,
        session_file=session,
        repairer=model,
        observer=observer,
        timeout_seconds=600,
        thinking="low",
    )
    writer = StagedPiWriter(
        ReportBackend(session, writer_client), source_char_limit=200000, include_review=False
    )
    workflow = ThreeActionWorkflow(
        researcher,
        evidence_threshold=threshold,
        projector=LLMProjector(model),
        writer=writer,
        user=user,
        config=WorkflowConfig(max_rounds=args.max_rounds),
        recorder=RunRecorder(directory),
        observer=observer,
        user_context=context,
    )
    try:
        result = workflow.run(args.query)
    finally:
        if args.persona_file:
            channel.save(directory)
    print(f"{result.status} ({result.termination}, {result.rounds} rounds) · {directory}")
    if result.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
