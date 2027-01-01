"""Post-research projection, report and viewers through the same component contracts."""

from .utils.logging import shorten
from .utils.trace import action_scope
from .utils.files import write_text
from .writer import ReportRequest, TemplateWriter
from .inference.factor_status import conditional_assumptions
from .viewer.graph import write_viewer


def finish_run(context, termination, projector, writer, recorder, observer):
    # The E step owns the view. If it already produced one (an argument projection built by
    # posterior vote), reuse it instead of regenerating a second, independent tree that would
    # silently discard the structural judgement. The editor is only needed when no such view
    # exists: non-user runs, or a user turn that never completed.
    plan_view = (
        context.user
        and context.user.last_assessment
        and context.user.last_assessment.research_state.get("version")
        in ("plan-graph.v1", "plan-graph.v2")
    )
    if context.projection.mode == "argument" and (context.projection.claim_links or plan_view):
        observer.emit(
            "projection.reused",
            f"Reusing the E-step view · {len(context.projection.concepts)} concepts · "
            f"{len(context.projection.claim_links)} claim links",
        )
        recorder.graph(context.graph)
        return _write_report(context, termination, writer, recorder, observer)
    observer.emit("projection.started", "Organizing claims into the user's concept tree…")
    try:
        if projector is None:
            raise ValueError("no organizer LLM configured")
        with action_scope(observer, "projection.final"):
            result = projector.project(context.graph, context.user_context)
            context.graph.set_projection(result.projection.to_dict())
        for issue in result.issues:
            context.issues.append(
                {"stage": "projection.final", "status": result.status, "message": issue}
            )
        observer.emit(
            "projection.finished",
            f"Concept tree ready · {len(context.projection.concepts)} concepts · {len(context.projection.claim_links)} claim links",
        )
    except Exception as exc:
        context.errors.append(f"argument projection failed: {exc}")
        observer.emit("projection.fallback", f"Keeping the initial plan view: {shorten(exc)}")
    recorder.graph(context.graph)

    return _write_report(context, termination, writer, recorder, observer)


def _write_report(context, termination, writer, recorder, observer):
    observer.emit("report.started", "Synthesizing the final report…")
    state = context.user
    evidence = {
        "public_context": state.explicit_context if state else context.user_context,
        "answers": [
            {k: o[k] for k in ("question", "text", "source") if k in o}
            for o in (state.belief.observations if state and state.belief else [])
            if o.get("kind") == "answer"
        ],
    }
    recorder.json("report-user-evidence.json", evidence)
    request = ReportRequest(
        context.query,
        context.plan,
        context.graph,
        termination,
        recorder.directory,
        context.user_context,
        evidence,
        conditional_assumptions(
            state.belief.factors, context.feedback.get("researched_unresolved_factors", ())
        )
        if state and hasattr(state.belief, "factors")
        else [],
    )
    try:
        with action_scope(observer, "report.synthesize"):
            result = (writer or TemplateWriter()).write(request)
        for issue in result.issues:
            context.issues.append({"stage": "report", "status": result.status, "message": issue})
        text = result.markdown
        write_text(recorder.directory / "report.md", text if text.endswith("\n") else text + "\n")
        observer.emit("report.finished", "Final report written")
    except Exception as exc:
        context.errors.append(f"report synthesis failed: {exc}")
        observer.emit(
            "report.fallback",
            f"Report synthesis failed; writing deterministic fallback: {shorten(exc)}",
        )
        text = TemplateWriter().write(request).markdown
        write_text(recorder.directory / "report.md", text if text.endswith("\n") else text + "\n")
    write_viewer(
        recorder.directory / "trajectory.jsonl",
        recorder.directory / "graph-viewer.html",
        final_graph=context.graph.to_dict(),
    )
