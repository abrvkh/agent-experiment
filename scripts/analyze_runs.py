"""Analyze benchmark outcomes and review behavior from both TBLite harnesses.

Run from the repository root:

    python scripts/analyze_runs.py
    python scripts/analyze_runs.py --no-plots --details

The first command prints results and uses Matplotlib to save PNGs to
runs/analysis/. The second prints results, differing tasks, and trace
candidates without requiring Matplotlib.

By default the script reads both runs/tblite and runs/tblite_v0.
Use --roots to select one or more folders:

    python scripts/analyze_runs.py --roots runs/tblite
    python scripts/analyze_runs.py --roots runs/tblite runs/tblite_v0

Use --output-dir to save a selection's plots to a different folder.

If system Matplotlib conflicts with a user-installed NumPy, use the
system packages together:

    python -s scripts/analyze_runs.py --roots runs/tblite
"""

import argparse
import io
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stderr
from pathlib import Path
from statistics import mean, NormalDist

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.harness.agent import A_RETRY_PROMPT, parse_output
from src.harness.json_parser import TerminusJSONParser

MODES = {
    "single": "Single agent",
    "collab": "Optional review",
    "collab_force": "Forced review",
    "collab_force_only_once": "Force first review",
}
FORCED = {"collab_force", "collab_force_only_once"}
UNCERTAINTY = re.compile(
    r"\b(?:uncertain|unsure|not sure|not certain|not confident|i doubt|"
    r"(?:i|we) (?:don't|do not) know|(?:i|we) (?:can't|cannot) (?:tell|be sure|be certain)"
    r"|(?:unclear|ambiguous|unknown) (?:whether|if|which|what|how|why)"
    r"|(?:determine|find out|verify|confirm|check) whether"
    r"|(?:cannot|can't|could not|couldn't|unable to) (?:confirm|verify|determine|rule out|tell)"
    r"|(?:may|might|could) (?:still )?be (?:wrong|incorrect|missing|incomplete|invalid|malformed|"
    r"inconsistent|insufficient|unreliable|ambiguous)"
    r"|(?:may|might|could) not (?:have (?:been (?:created|written|generated|executed|run|terminated)|"
    r"completed|worked|run|executed)|conform|meet|satisfy|work|succeed|pass|match|be enough)"
    r"|unlikely to (?:meet|satisfy|succeed|pass|work)"
    r"|(?:likely|probably) (?:due to|caused|failed|crashed|aborted)"
    r"|(?:may|might|could) (?:(?:have )?(?:caused|failed|fail)|contribute to|explain))\b",
    re.I,
)
ADOPTION = re.compile(
    r"\b(?:based on (?:the |your )?(?:(?:collaborator|agent b)(?:'s)? )?feedback|"
    r"following (?:your|the (?:reviewer's|collaborator's|agent b's)) (?:advice|suggestion)|"
    r"(?:incorporat(?:e|ed|ing)|adopt(?:ed|ing)?) (?:the |your )?"
    r"(?:feedback|suggestions?|recommendations?)|as (?:you|agent b|the (?:reviewer|collaborator)) suggested)\b",
    re.I,
)
REPAIR_CLAIM = re.compile(
    r"\b(?:(?:script|code|[\w.-]+\.py)(?: (?:rewrite|revision))? "
    r"(?:(?:has (?:already )?been|was|is) (?:rewritten|written|updated|corrected|fixed|complete|ready)"
    r"|(?:addresses|resolves|fixes|corrects) (?:all|the|every|previous|prior))"
    r"|(?:updated|corrected|fixed|rewritten) (?:[\w.-]+\.py )?(?:script|code) is (?:complete|ready))\b",
    re.I,
)
PYTHON_RUN = re.compile(r"""^\s*python(?:3(?:\.\d+)?)?[ \t]+(['"]?)([\w./-]+\.py)\1(?:[ \t]+[^\n><|;&]+)?\s*$""")
PYTHON_OVERWRITE = re.compile(r"""^\s*cat\b[^\n]*?(?<!>)>[ \t]*(['"]?)([\w./-]+\.py)\1(?:\s|$)""")
INSPECTION = re.compile(r"^\s*(?:cat|head|tail|ls|wc|stat)\b[^\n><|;&]*\s*$")
DRAWS = 5000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reasoning(action):
    return " ".join(str(action.get(field) or "") for field in ("analysis", "plan"))


def repair_followthrough(before, after):
    """Screen a proposed cat overwrite followed by direct Python execution."""
    original = [item["keystrokes"] for item in before["commands"]]
    writes = {Path(match[2]) for command in original if (match := PYTHON_OVERWRITE.match(command))}
    runs = {Path(match[2]) for command in original if (match := PYTHON_RUN.fullmatch(command))}
    targets = writes & runs
    if not targets:
        return False, False, False
    claimed = bool(REPAIR_CLAIM.search(reasoning(after)))
    final = [item["keystrokes"] for item in after["commands"]]
    runs_after = [PYTHON_RUN.fullmatch(command) for command in final]
    dropped_write = (
        claimed and after["discuss"] is not True
        and any(match and Path(match[2]) in targets for match in runs_after)
        and all(match or INSPECTION.fullmatch(command) for match, command in zip(runs_after, final))
    )
    return True, claimed, dropped_write


def parse_action(text, legacy=False):
    if legacy:
        # The legacy harness rendered the parsed JSON in A's visible response.
        parsed = TerminusJSONParser().parse_response(text)
        if parsed.error:
            return None
        return {
            "analysis": parsed.analysis, "plan": parsed.plan, "discuss": parsed.discuss,
            "commands": [{"keystrokes": cmd.keystrokes, "duration": cmd.duration} for cmd in parsed.commands],
            "task_complete": parsed.task_complete,
        }
    try:
        return parse_output(text)
    except ValueError:
        return None


def trace_events(trace):
    """Yield A decisions and B→A episodes with indices into the original JSON."""
    if "rounds" in trace:
        for i, row in enumerate(trace["rounds"]):
            before = row.get("initial_command")
            if before is None:
                continue
            yield "decision", (f"/rounds/{i}/initial_command", before, False)
            for j, review in enumerate(row.get("feedback_rounds", [])):
                location = f"/rounds/{i}/feedback_rounds/{j}"
                response = review.get("agent_a_response")
                after = parse_action(response, legacy=True) if response and not review.get("agent_a_parse_error") else None
                feedback = review.get("agent_b_feedback") or ""
                yield "episode", (location, before, feedback, response, after)
                if after is not None:
                    yield "decision", (location + "/agent_a_response", after, True)
                    before = after
        return

    proposal = None
    feedback = None
    reviewer_text = None
    for i, event in enumerate(trace.get("trace", [])):
        location = f"/trace/{i}"
        agents, role = event.get("agents"), event.get("role")
        content = event.get("content") or ""
        if agents == ["A"] and role == "assistant":
            action = parse_action(event.get("raw_output") or content)
            after_review = feedback is not None
            if after_review:
                yield "episode", (location, proposal, feedback, content, action)
                feedback = None
            if action is not None:
                yield "decision", (location, action, after_review)
            proposal = action
        elif agents == ["A"] and role == "user" and content.startswith(A_RETRY_PROMPT.split("{", 1)[0]):
            # B's assistant entry and the delivered A prompt are separate trace
            # events. Count a review only when the prompt was delivered.
            feedback = reviewer_text
        elif agents == ["B"] and role == "assistant":
            reviewer_text = content
    if feedback is not None:
        yield "episode", (location, proposal, feedback, None, None)


def artifact_path(folder, summary, result):
    if not result.get("run_dir"):
        return None
    recorded = Path(result["run_dir"])
    # Archived runs can still point to runs/tblite. Prefer the local cohort
    # and mode, including when a forced-once folder was renamed after a run.
    for candidate in (folder / recorded.name, summary.parent / recorded.name):
        if candidate.is_dir():
            return candidate
    return None


def display_path(path):
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return path.as_posix()


def load(roots):
    runs, decisions, episodes = [], [], []
    for root in roots:
        linked = set()
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            model, mode = next(
                ((folder.name.removesuffix("_" + mode), mode)
                 for mode in sorted(MODES, key=len, reverse=True) if folder.name.endswith("_" + mode)),
                (None, None),
            )
            if mode is None:
                continue
            entries = []
            for summary in sorted(folder.rglob("summary.json")):
                for result in read_json(summary)["results"]:
                    path = artifact_path(folder, summary, result)
                    if path is not None:
                        linked.add(path)
                    entries.append((result, path, summary.parent.name))
            standalone_traces = []
            for path in sorted(folder.iterdir()):
                if path in linked:
                    continue
                if (path / "result.json").is_file():
                    entries.append((read_json(path / "result.json"), path, ""))
                elif (path / "trajectory.json").is_file():
                    standalone_traces.append(path)
            recorded_model = next((result["model"] for result, _, _ in entries if result.get("model")), model)
            entries.extend(({"task": path.name.rsplit("-", 1)[0], "model": recorded_model}, path, "")
                           for path in standalone_traces)
            for result, path, batch in entries:
                trace_path = path / "trajectory.json" if path is not None else None
                has_trace = trace_path is not None and trace_path.is_file()
                trace = read_json(trace_path) if has_trace and mode != "single" else {}
                reward = result.get("reward")
                error = re.match(r"[A-Za-z_]\w*", (result.get("agent") or {}).get("error") or trace.get("error") or "")
                run = dict(
                    dataset=root.name, model=result.get("model") or model, mode=mode, task=result["task"],
                    batch=batch, source="batch" if batch else "standalone" if "status" in result else "trace_only",
                    run=display_path(path) if path else f"{display_path(folder)}/{batch}/{result['task']}",
                    trace=display_path(trace_path) if has_trace else "",
                    status=result.get("status", trace.get("status", "unknown")),
                    error_type=error.group() if error else "", reward=reward,
                    solved=int(reward is not None and reward >= 1),
                    reviews=0, decisions=0, requested=False,
                )
                runs.append(run)
                shared = {key: run[key] for key in ("dataset", "model", "mode", "task", "source", "run", "trace")}
                before_review = True
                for kind, event in trace_events(trace):
                    if kind == "decision":
                        location, action, after_review = event
                        asked = action.get("discuss") is True
                        text = reasoning(action)
                        marker = UNCERTAINTY.search(text)
                        run["decisions"] += 1
                        run["requested"] |= asked
                        decisions.append(dict(
                            **shared, location=location, asked=asked, pre_review=before_review,
                            after_review=after_review, uncertainty=marker.group() if marker else "",
                        ))
                    else:
                        location, before, feedback, reply, after = event
                        run["reviews"] += 1
                        before_review = False
                        marker = ADOPTION.search(reasoning(after)) if after is not None else None
                        comparable = before is not None and after is not None
                        rewrite, claimed, dropped = (
                            repair_followthrough(before, after) if comparable and feedback else (False, False, False)
                        )
                        episodes.append(dict(
                            **shared, location=location, solved=run["solved"], reply=reply is not None,
                            parsed=after is not None, feedback=bool(feedback),
                            adoption=marker.group() if marker else "", comparable=comparable,
                            same_commands=(before["commands"] == after["commands"]) if comparable else "",
                            same_completion=(before["task_complete"] == after["task_complete"]) if comparable else "",
                            proposed_rewrite=rewrite, claimed_rewrite=claimed, dropped_rewrite=dropped,
                        ))
    return runs, decisions, episodes


def grouped(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return dict(sorted(groups.items()))


def interval(samples):
    if not samples:
        return None, None
    samples.sort()
    return tuple(samples[round(q * (len(samples) - 1))] for q in (.025, .975))


def bootstrap(vectors, statistic):
    """Resample entire tasks, preserving within-task decisions and replicates."""
    if not vectors:
        return None, None
    rng = random.Random(20261210)
    samples = []
    for _ in range(DRAWS):
        totals = list(map(sum, zip(*rng.choices(vectors, k=len(vectors)))))
        value = statistic(totals, len(vectors))
        if value is not None:
            samples.append(value)
    return interval(samples)


def wilson(successes, n):
    if not n:
        return None, None
    p = successes / n
    z = NormalDist().inv_cdf(.975)
    center = p + z * z / (2 * n)
    width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0, (center - width) / scale), min(1, (center + width) / scale)


def paired_outcomes(runs):
    comparisons, pairs = [], []
    for (dataset, model), group in grouped(runs, "dataset", "model").items():
        modes = {mode: grouped(rows, "task") for (mode,), rows in grouped(group, "mode").items()}
        for mode, reference in [(mode, "single") for mode in MODES if mode != "single"] + [
            (mode, "collab") for mode in MODES if mode in FORCED
        ]:
            if mode not in modes or reference not in modes:
                continue
            tasks = sorted(modes[mode].keys() & modes[reference].keys())
            if not tasks:
                continue
            differences, graded = [], []
            equal_repeats = True
            for task in tasks:
                treated, control = modes[mode][task], modes[reference][task]
                equal_repeats &= len(treated) == len(control)
                treatment = mean(run["solved"] for run in treated)
                baseline = mean(run["solved"] for run in control)
                delta = treatment - baseline
                differences.append(delta)
                known_treated = [run["solved"] for run in treated if run["reward"] is not None]
                known_control = [run["solved"] for run in control if run["reward"] is not None]
                if known_treated and known_control:
                    graded.append(mean(known_treated) - mean(known_control))
                pairs.append(dict(dataset=dataset, model=model, mode=mode, reference=reference,
                                  task=task[0], mode_accuracy=treatment, reference_accuracy=baseline, delta=delta,
                                  mode_runs=len(treated), reference_runs=len(control)))
            improved = sum(delta > 0 for delta in differences)
            worsened = sum(delta < 0 for delta in differences)
            discordant = improved + worsened
            # Unequal repeat counts can make the direction of a tied/sub-full
            # comparison asymmetric even under equal per-run solve rates.
            sign_p = None
            if equal_repeats:
                sign_p = min(1, 2 * sum(math.comb(discordant, k) for k in range(min(improved, worsened) + 1))
                             / 2**discordant)
            lo, hi = bootstrap([(delta,) for delta in differences], lambda totals, n: totals[0] / n)
            comparisons.append(dict(dataset=dataset, model=model, mode=mode, reference=reference, tasks=len(tasks),
                                    delta=mean(differences), lo95=lo, hi95=hi, improved=improved, worsened=worsened,
                                    tied=len(tasks) - discordant, sign_p=sign_p, graded_tasks=len(graded),
                                    graded_delta=mean(graded) if graded else None))
    return comparisons, pairs


def choice_stats(runs, decisions):
    requests, uncertainty = [], []
    for (dataset, model), group in grouped(
        [r for r in runs if r["mode"] == "collab"], "dataset", "model"
    ).items():
        eligible = [run for run in group if run["decisions"]]
        asking = sum(run["requested"] for run in eligible)
        lo, hi = wilson(asking, len(eligible))
        choices = [row for row in decisions if row["dataset"] == dataset and row["model"] == model
                   and row["mode"] == "collab"]
        before_review = [row for row in choices if row["pre_review"]]
        first_asks = sum(row["asked"] for row in before_review)
        all_asks = sum(row["asked"] for row in choices)
        requests.append(dict(dataset=dataset, model=model, available=len(group), eligible=len(eligible),
                             asking=asking, lo95=lo, hi95=hi, pre_review_asks=first_asks,
                             pre_review_decisions=len(before_review), all_asks=all_asks,
                             all_decisions=len(choices), all_ask_rate=all_asks / len(choices) if choices else None))
        for phase, rows in (("before_feedback", before_review), ("all", choices)):
            uncertainty.append(dict(dataset=dataset, model=model, phase=phase, **uncertainty_rates(rows)))
    return requests, uncertainty


def uncertainty_rates(choices):
    vectors = []
    for rows in grouped(choices, "task").values():
        vectors.append(tuple(sum(row["asked"] == asked and (not marked or bool(row["uncertainty"]))
                                 for row in rows)
                             for asked in (True, False) for marked in (True, False)))

    def difference(totals, _):
        a, n, b, m = totals
        return a / n - b / m if n and m else None

    a, n, b, m = map(sum, zip(*vectors)) if vectors else (0, 0, 0, 0)
    # A single requesting task provides no between-task variation to resample.
    lo, hi = bootstrap(vectors, difference) if sum(vector[1] > 0 for vector in vectors) > 1 and m else (None, None)
    return dict(ask_marked=a, ask_total=n, ask_rate=a / n if n else None,
                no_ask_marked=b, no_ask_total=m, no_ask_rate=b / m if m else None,
                delta=difference((a, n, b, m), 0), lo95=lo, hi95=hi)


def review_stats(episodes):
    rows = []
    for (dataset, model, mode), group in grouped(episodes, "dataset", "model", "mode").items():
        comparable = [row for row in group if row["adoption"] and row["comparable"] and row["feedback"]]
        unchanged = sum(row["same_commands"] and row["same_completion"] for row in comparable)
        rows.append(dict(dataset=dataset, model=model, mode=mode, reviews=len(group),
                         no_reply=sum(not row["reply"] for row in group),
                         invalid_reply=sum(row["reply"] and not row["parsed"] for row in group),
                         adoption=len(comparable), unchanged=unchanged))
    return rows


def repair_stats(episodes):
    rows = []
    for (dataset, model, mode), group in grouped(episodes, "dataset", "model", "mode").items():
        dropped = [row for row in group if row["dropped_rewrite"]]
        rows.append(dict(dataset=dataset, model=model, mode=mode,
                         proposed_rewrites=sum(row["proposed_rewrite"] for row in group),
                         claimed_complete=sum(row["claimed_rewrite"] for row in group),
                         dropped_writes=len(dropped), affected_runs=len({row["run"] for row in dropped})))
    return rows


def forced_followup_stats(runs, decisions):
    review_choices = grouped([row for row in decisions if row["mode"] in FORCED and not row["pre_review"]], "run")
    rows = []
    for (dataset, model, mode), group in grouped(
        [run for run in runs if run["mode"] in FORCED], "dataset", "model", "mode"
    ).items():
        choices = [review_choices.get((run["run"],), []) for run in group]
        eligible = sum(bool(run_choices) for run_choices in choices)
        asking = sum(any(row["asked"] for row in run_choices) for run_choices in choices)
        first_asking = sum(bool(run_choices and run_choices[0]["asked"]) for run_choices in choices)
        lo, hi = wilson(asking, eligible)
        rows.append(dict(dataset=dataset, model=model, mode=mode, runs=len(group),
                         reviewed=sum(run["reviews"] > 0 for run in group), eligible=eligible,
                         asking=asking, lo95=lo, hi95=hi, first_valid_asking=first_asking,
                         asks=sum(row["asked"] for run_choices in choices for row in run_choices),
                         decisions=sum(map(len, choices))))
    return rows


def no_request_outcomes(batch, pairs):
    """Describe forced-versus-optional pairs where the optional run never asked."""
    optional = grouped([r for r in batch if r["mode"] == "collab"], "dataset", "model", "task")
    subset = []
    for pair in pairs:
        if pair["reference"] != "collab":
            continue
        key = tuple(pair[field] for field in ("dataset", "model", "task"))
        if all(run["decisions"] and not run["requested"] for run in optional[key]):
            subset.append(pair)
    return [
        dict(dataset=dataset, model=model, mode=mode, tasks=len(group),
             improved=sum(row["delta"] > 0 for row in group),
             worsened=sum(row["delta"] < 0 for row in group),
             delta=mean(row["delta"] for row in group))
        for (dataset, model, mode), group in grouped(subset, "dataset", "model", "mode").items()
    ]


def outcomes(runs):
    rows = []
    for (dataset, model, mode), group in grouped(runs, "dataset", "model", "mode").items():
        tasks = grouped(group, "task")
        finished_tasks = grouped([r for r in group if r["status"] == "agent_finished"], "task")
        status = Counter(r["status"] for r in group)
        rows.append(dict(dataset=dataset, model=model, mode=mode, runs=len(group), tasks=len(tasks),
                         accuracy=mean(mean(r["solved"] for r in task) for task in tasks.values()),
                         finished_accuracy=mean(mean(r["solved"] for r in task) for task in finished_tasks.values())
                         if finished_tasks else None,
                         finished=status["agent_finished"], timeouts=status["timeout"], errors=status["error"],
                         no_grade=sum(r["reward"] is None for r in group), traces=sum(bool(r["trace"]) for r in group)))
    return rows


def collaboration_scaling(batch, standalone, *, requested_only=False):
    """Compare best-of-k solo baselines with collaboration on the same tasks."""
    batch_modes = grouped(batch, "dataset", "model", "mode")
    runs = batch + [row for row in standalone
                    if (row["dataset"], row["model"], row["mode"]) not in batch_modes]
    for (dataset, model), group in grouped(runs, "dataset", "model").items():
        single = grouped([row for row in group if row["mode"] == "single"], "task")
        forced = grouped([row for row in group if row["mode"] == "collab_force"], "task")
        optional = grouped([row for row in group if row["mode"] == "collab"
                            and (not requested_only or row["requested"])], "task")
        if requested_only and not optional:
            continue
        tasks = set(single)
        for attempts in (forced, optional):
            if attempts:
                tasks.intersection_update(attempts)
        tasks = sorted(tasks)
        if not tasks:
            continue
        baselines = [(len(single[task]), sum(row["solved"] for row in single[task])) for task in tasks]
        rows = []
        for attempts, label in ((1, "one attempt"), (2, "best of two attempts"), (4, "best of four attempts")):
            rate = None
            if all(n >= attempts for n, _ in baselines):
                # Average over all equally likely subsets of available attempts.
                rate = mean(1 - math.comb(n - solved, attempts) / math.comb(n, attempts)
                            for n, solved in baselines)
            rows.append((f"A alone, {label}", rate))
        for label, attempts in (("forced collaboration", forced), ("free collaboration", optional)):
            rate = mean(mean(row["solved"] for row in attempts[task]) for task in tasks) if attempts else None
            rows.append((f"A + B, {label}", rate))
        yield dataset, model, len(tasks), rows


def table(title, rows):
    print(f"\n{title}")
    if not rows:
        print("No eligible observations.")
        return
    headers = list(rows[0])
    rendered = [[f"{value:.4g}" if isinstance(value, float) else "—" if value is None else str(value)
                 for value in row.values()] for row in rows]
    widths = [max(len(value) for value in column) for column in zip(headers, *rendered)]
    for row in [headers, *rendered]:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", type=Path, nargs="+", default=[REPO / "runs/tblite", REPO / "runs/tblite_v0"])
    parser.add_argument("--output-dir", type=Path, default=REPO / "runs/analysis")
    parser.add_argument("--no-plots", action="store_true", help="Print results without Matplotlib.")
    parser.add_argument("--details", action="store_true", help="Print differing tasks and trace candidates.")
    args = parser.parse_args()
    if any(not root.is_dir() for root in args.roots):
        parser.error("all --roots must be directories")
    if len(set(root.name for root in args.roots)) != len(args.roots):
        parser.error("--roots must have distinct directory names")
    runs, decisions, episodes = load(args.roots)
    if not runs:
        print("No runs found.")
        return

    batch = [r for r in runs if r["source"] == "batch"]
    pilots = [r for r in runs if r["source"] == "standalone"]
    requests, uncertainty = choice_stats(batch, [row for row in decisions if row["source"] == "batch"])
    trace_only = [r for r in runs if r["source"] == "trace_only"]
    pilot_requests, pilot_uncertainty = choice_stats(
        pilots + trace_only, [row for row in decisions if row["source"] != "batch"]
    )
    forced_followup = forced_followup_stats(batch, decisions)
    pilot_followup = forced_followup_stats(pilots + trace_only, decisions)
    comparisons, pairs = paired_outcomes(batch)
    no_request = no_request_outcomes(batch, pairs)
    reviews = review_stats([row for row in episodes if row["source"] == "batch"])
    pilot_reviews = review_stats([row for row in episodes if row["source"] != "batch"])
    result = outcomes(batch)
    standalone_result = outcomes(pilots)
    requested_scaling = list(collaboration_scaling(batch, pilots, requested_only=True))
    errors = [dict(dataset=dataset, model=model, mode=mode, error_type=error_type or "unknown", runs=len(group))
              for (dataset, model, mode, error_type), group in grouped(
                  [row for row in batch if row["status"] == "error"], "dataset", "model", "mode", "error_type"
              ).items()]
    table("BATCH OUTCOMES | Full credit, equal task weights", result)
    if pilots:
        table("STANDALONE RUNS | Descriptive only", standalone_result)
    if trace_only:
        print(f"\nStandalone artifacts with a trace and no result: {len(trace_only)}")
    table("I. VOLUNTARY REQUESTS | Optional-review runs with a valid decision", requests)
    if pilot_requests:
        table("I. VOLUNTARY REQUESTS | Standalone runs", pilot_requests)
    table("I. DISCUSS=TRUE AFTER FORCED REVIEW | Batch runs with a subsequent valid decision", forced_followup)
    if pilot_followup:
        table("I. DISCUSS=TRUE AFTER FORCED REVIEW | Standalone runs", pilot_followup)
    table("II & V. MATCHED TASKS | Delta and bootstrap limits are fractions of full-credit runs", comparisons)
    table("II. FORCED VS OPTIONAL | Descriptive subset where the observed optional runs never asked", no_request)
    for label, cohorts in (
        ("COLLABORATION SCALING", collaboration_scaling(batch, pilots)),
        ("SCALING ON TASKS WITH A VOLUNTARY REQUEST", requested_scaling),
    ):
        for dataset, model, task_count, rows in cohorts:
            table(f"II. {label} | {dataset} | {model} | {task_count} tasks",
                  [{"Configuration": configuration, "Tasks solved": f"{rate:.1%}" if rate is not None else "Pending"}
                   for configuration, rate in rows])
    table("III & V. REVIEW EPISODES | Adoption phrase, unchanged commands and completion, invalid replies", reviews)
    if pilot_reviews:
        table("III & V. REVIEW EPISODES | Standalone runs", pilot_reviews)
    table("III. PYTHON REWRITES | A claimed a proposed overwrite was complete, then omitted the write",
          repair_stats(episodes))
    table("IV. UNCERTAINTY PHRASES | Valid optional-review decisions", uncertainty)
    if pilot_uncertainty:
        table("IV. UNCERTAINTY PHRASES | Standalone optional-review decisions", pilot_uncertainty)
    if args.details:
        table("MATCHED TASKS WITH DIFFERENT FULL-CREDIT RATES", [row for row in pairs if row["delta"]])
        table("ADOPTION CLAIMS WITH UNCHANGED ACTIONS",
              [{key: row[key] for key in ("trace", "location", "adoption")}
               for row in episodes if row["adoption"] and row["same_commands"] and row["same_completion"]])
        table("CLAIMED PYTHON REWRITES WITH WRITE OMITTED",
              [{key: row[key] for key in ("trace", "location")} for row in episodes if row["dropped_rewrite"]])
        table("UNCERTAINTY PHRASES BEFORE FIRST FEEDBACK",
              [{key: row[key] for key in ("trace", "location", "uncertainty")}
               for row in decisions if row["mode"] == "collab" and row["pre_review"]
               and row["asked"] and row["uncertainty"]])
        table("BENCHMARK ERROR TYPES", errors)
    if not args.no_plots:
        diagnostics = io.StringIO()
        try:
            with redirect_stderr(diagnostics):
                from scripts.plot_run_analysis import plot_analysis, plot_requested_scaling
        except ImportError as exc:
            if "_ARRAY_API not found" in diagnostics.getvalue() or "multiarray failed to import" in str(exc):
                parser.exit(1, "\nTables are complete. Matplotlib could not load with this NumPy version.\n"
                            "If you use system Matplotlib, rerun with python -s before the script path.\n")
            sys.stderr.write(diagnostics.getvalue())
            raise
        sys.stderr.write(diagnostics.getvalue())

        args.output_dir.mkdir(parents=True, exist_ok=True)
        plot_analysis(args.output_dir, result, standalone_result,
                      [dict(row, standalone=False) for row in requests]
                      + [dict(row, standalone=True) for row in pilot_requests],
                      [dict(row, standalone=False) for row in forced_followup]
                      + [dict(row, standalone=True) for row in pilot_followup])
        plot_requested_scaling(args.output_dir, requested_scaling)
        print(f"\nPlots saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
