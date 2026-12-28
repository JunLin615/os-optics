"""Publish a replay-verified proposal in a new folder, leaving the source Plan untouched."""

from copy import copy

from .component_trials import encode
from .directory import MECHANICAL_DIR, PlanDirectory
from .workflow import open_plan


def _copy_history(plan, destination):
    """Copy only journal-bound inputs. Preserve replay entries and historical evidence."""
    target = PlanDirectory.at(destination)
    with target.locked():
        for line in plan.history():
            if line.result.replayed:
                target.append_line(line)
                continue
            rev = plan.revision(line.result_revision)
            documents = {
                b.sha256: (plan.path / MECHANICAL_DIR / f"{b.sha256}.json").read_bytes()
                for b in rev.bindings.mechanical
                if b.publisher.value == "USER"
            }
            run = rev.bindings.optics_run
            pin = rev.external_collision_sha256
            target.commit(
                rev,
                plan.project(rev),
                line,
                user_documents=documents,
                run_record=plan.directory.run_record(run.local_validation_hash.digest) if run else None,
                collision=plan.directory.collision_bytes(pin) if pin else None,
            )


def stage_proposal(planner, report, snapshot, request, folder):
    """Reopen the optimized snapshot against a new branch before it becomes visible."""
    source = open_plan(planner.path, catalog=planner.optical, mechanical=planner.sources)
    plan = folder / "plan"
    _copy_history(source, plan)
    candidate = open_plan(plan, catalog=planner.optical, mechanical=planner.sources)
    candidate.edit(report["ops"], expected_base=report["base_digest"], require_check=True)
    replay = copy(planner)
    replay.pins = dict(planner.pins)
    replay.path = plan
    replay.reopen(snapshot)
    for name, obj in (("request", request), ("optimization", report), ("composition", snapshot)):
        (folder / f"{name}.json").write_bytes(encode(obj) + b"\n")
