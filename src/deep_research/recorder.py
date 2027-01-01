"""One run's file layout, snapshots and detailed audit records."""

from pathlib import Path
from .utils.files import write_json, write_text, append_jsonl
from .utils.trace import trace_context


class RunRecorder:
    def __init__(self, directory):
        self.directory = Path(directory)

    def start(self):
        write_text(self.directory / "trajectory.jsonl", "")

    def graph(self, graph):
        write_json(self.directory / "graph.json", graph.to_dict())

    def research_checkpoint(self, graph, plan, raw, feedback):
        self.graph(graph)
        write_json(
            self.directory / "research-checkpoint.json",
            {
                "round": graph.rounds,
                "plan": plan.to_dict(),
                "raw_response": raw,
                "graph": graph.to_dict(),
                "feedback": feedback,
            },
        )

    def round(self, record):
        append_jsonl(self.directory / "trajectory.jsonl", record)

    def belief(self, belief):
        write_json(self.directory / "user-belief.json", belief.to_dict())

    def user_step(self, record, belief):
        append_jsonl(self.directory / "user-trajectory.jsonl", record)
        self.belief(belief)

    def observation(self, question, answer, source):
        # Persist external input before a slow/failing likelihood call. Hypothetical
        # answer partitions never pass through this entry point.
        append_jsonl(
            self.directory / "user-observations.jsonl",
            {**trace_context.get(), "question": question, "answer": answer, "source": source},
        )

    def json(self, name, value):
        write_json(self.directory / name, value)

    def model_call(self, name, value):
        append_jsonl(self.directory / name, value)
