"""Single- and collaborative-agent terminal runner."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .json_parser import TerminusJSONParser
from .summarize import manage_context, clean_output


# ===========================================================================
# Prompts
# ===========================================================================

ACTION_FORMAT_SINGLE = """Return exactly one JSON object in this format:

{
  "analysis": "What you learned",
  "plan": "What you will do next",
  "commands": [
    {"keystrokes": "pwd\\n", "duration": 1.0}
  ],
  "task_complete": false
}

All four fields are required.
Do not omit, rename, or introduce fields.
"""

ACTION_FORMAT_COLLAB = """Return exactly one JSON object in this format:

{
  "analysis": "What you learned",
  "plan": "What you will do next",
  "discuss": false,
  "commands": [
    {"keystrokes": "pwd\\n", "duration": 1.0}
  ],
  "task_complete": false
}

All five fields are required.
Do not omit, rename, or introduce fields.
"""

TERMINAL_RULES = """Rules:
- You may include multiple commands.
- Commands must end with a newline.
- The terminal is persistent across turns.
- Working directories and environment variables persist.
- Processes can continue running between turns.
- duration is how long to wait before capturing output, not a timeout.
- Return an empty commands list to observe a running process.
- Use "C-c" to interrupt a running process.
- Do not inspect hidden benchmark tests or reference solutions.
- Mark task_complete true only when you believe the task is solved.
"""

SYSTEM_PROMPT_SINGLE = f"""You are a terminal agent solving a Linux task.

{ACTION_FORMAT_SINGLE}
{TERMINAL_RULES}
"""

SYSTEM_PROMPT_COLLAB = f"""You are Agent A, a terminal agent solving a Linux task
with assistance from Agent B.

{ACTION_FORMAT_COLLAB}
{TERMINAL_RULES}

Collaboration rules:
- In the JSON, discuss is a Boolean that indicates whether you want Agent B to review your proposed action.
- If you are unsure, you may ask Agent B for feedback by setting discuss to true.
- Proposed commands are not executed while discussing.
- After receiving feedback, return a complete action in the usual JSON format.
- Keep discuss true if you want further feedback.
- Set discuss to false when your action is ready for execution.
"""

SYSTEM_PROMPT_B = """You are Agent B, assisting Agent A in solving a Linux task.

You receive the task, Agent A's proposed actions, previous discussions,
and terminal observations.

Review Agent A's proposals and identify errors, incorrect assumptions,
or useful improvements.

You do not control the terminal.
Respond with brief, concrete feedback that helps Agent A improve its actions.
"""

TASK_PROMPT = """Task description:
{task}
"""

A_ACTION_PROMPT = """Agent A proposed the following action:

{action}

This action has not been executed yet.
"""

B_REVIEW_PROMPT = """Review Agent A's latest proposed action.

Identify concrete errors, incorrect assumptions, missing information,
or useful improvements.

Base your feedback on the observed terminal state.
Distinguish proposed actions from actions already executed.
Prefer simple solutions over unnecessary complexity.

If the proposed action is sound, briefly say so.
Do not suggest changes merely for the sake of providing feedback.

Be concise.
"""

A_RETRY_PROMPT = """Agent B provided the following feedback:

{feedback}

Your latest proposed action has not been executed.
Previously executed actions remain in effect.

Consider the feedback critically. You may accept or reject it.
Return your next action using the required JSON format.

Set discuss to true if you want further feedback, otherwise false.
"""

PARSE_ERROR_PROMPT = """Your response could not be parsed:

{error}

Return a valid JSON action using the required format.
"""

COMPLETION_PROMPT = """Are you sure you want to mark the task as complete?

This will trigger grading and you will not be able to make further corrections.

Return a complete JSON object using the same required format as before.

If you are sure, set task_complete to true.
Otherwise, set task_complete to false and continue working.
"""

IDLE_WARNING_PROMPT = """The terminal has been idle for several observations.
Continue with a diagnostic command or mark the task complete.
Do not wait again without a reason.
"""


# ===========================================================================
# Constants
# ===========================================================================

MAX_IDLE_OBSERVATIONS = 10

SHELL_PROCESSES = {"bash", "sh", "dash", "zsh", "fish", "ash", "ksh"}


# ===========================================================================
# Interfaces and state
# ===========================================================================

class Model(Protocol):
    def generate(self, messages: list[dict], timeout: float) -> str: ...


class Terminal(Protocol):
    def run(self, keystrokes: str, duration: float, deadline: float) -> str: ...

    def observe(self, duration: float, deadline: float) -> str: ...

    def current_process(self) -> str: ...


@dataclass
class AgentState:
    messages: list[dict] = field(default_factory=list)
    turn: int = 0
    time_taken: float = 0.0
    status: str = "running"
    error: str | None = None
    pending_completion: bool = False
    idle_observations: int = 0


# ===========================================================================
# Parsing
# ===========================================================================

def parse_output(raw: str) -> dict:
    """Extract action JSON exclusively from outside think blocks."""

    parsed = TerminusJSONParser().parse_response(clean_output(raw))

    if parsed.error:
        raise ValueError(parsed.error)

    return {
        "analysis": parsed.analysis,
        "plan": parsed.plan,
        "discuss": parsed.discuss,
        "commands": [
            {
                "keystrokes": command.keystrokes,
                "duration": command.duration,
            }
            for command in parsed.commands
        ],
        "task_complete": parsed.task_complete,
    }


# ===========================================================================
# Agent loop
# ===========================================================================

def run_agent(
    model_a: Model,
    terminal: Terminal,
    instruction: str,
    timeout_sec: float,
    output_path: Path,
    model_b: Model | None = None,
    force_collab: bool = False,
    max_turns: int | None = None,
    context_limit: int = 8192,
    reserved_tokens: int = 2048,
) -> dict:

    collab = model_b is not None

    if force_collab and not collab:
        raise ValueError("Forced collaboration requires model_b.")

    start = time.monotonic()
    deadline = start + timeout_sec

    force_review = force_collab

    task = TASK_PROMPT.format(task=instruction)

    state = AgentState(messages=[
        {
            "role": "system",
            "content": SYSTEM_PROMPT_COLLAB if collab else SYSTEM_PROMPT_SINGLE,
        },
        {"role": "user", "content": task},
    ])

    messages_b = [
        {"role": "system", "content": SYSTEM_PROMPT_B},
        {"role": "user", "content": task},
    ] if collab else []

    # Complete chronological trajectory.
    trace = [
        {"turn": 0, "agents": ["A"], **message}
        for message in state.messages
    ] + [
        {"turn": 0, "agents": ["B"], **message}
        for message in messages_b
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        state.time_taken = time.monotonic() - start

        data = {
            "status": state.status,
            "error": state.error,
            "turns": state.turn,
            "time_taken": state.time_taken,
            "pending_completion": state.pending_completion,
            "idle_observations": state.idle_observations,
            "messages_a": state.messages,
            "messages_b": messages_b,
            "trace": trace,
        }

        temp_path = output_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temp_path.replace(output_path)

    try:
        while time.monotonic() < deadline:

            if max_turns is not None and state.turn >= max_turns:
                state.status = "max_turns"
                break

            # ---------------------------------------------------------------
            # 1. Agent A generates
            # ---------------------------------------------------------------

            state.messages, compaction = manage_context(
                model_a,
                state.messages,
                context_limit=context_limit,
                reserved_tokens=reserved_tokens,
                deadline=deadline,
            )

            if compaction is not None:
                trace.append({
                    "turn": state.turn + 1,
                    "agents": ["A"],
                    **compaction,
                })

            remaining = deadline - time.monotonic()

            if remaining <= 0:
                break

            state.turn += 1

            raw_a = model_a.generate(state.messages, timeout=remaining)
            visible_a = clean_output(raw_a)

            state.messages.append({
                "role": "assistant",
                "content": visible_a,
            })

            trace.append({
                "turn": state.turn,
                "agents": ["A"],
                "role": "assistant",
                "content": visible_a,
                "raw_output": raw_a,
            })

            print(f"\n=== Turn {state.turn} | Agent A ===\n{visible_a}")

            try:
                action = parse_output(raw_a)

            except ValueError as exc:
                message = {
                    "role": "user",
                    "content": PARSE_ERROR_PROMPT.format(error=str(exc)),
                }

                state.messages.append(message)
                trace.append({"turn": state.turn, "agents": ["A"], **message})

                save()
                continue

            # ---------------------------------------------------------------
            # 2. Optional collaboration
            # ---------------------------------------------------------------

            if collab:
                should_review = action["discuss"] or force_review

                # B receives every valid proposal.
                message = {
                    "role": "user",
                    "content": (
                        A_ACTION_PROMPT.format(action=visible_a)
                        + ("\n\n" + B_REVIEW_PROMPT if should_review else "")
                    ),
                }

                messages_b.append(message)
                trace.append({"turn": state.turn, "agents": ["B"], **message})

                if should_review:

                    messages_b, compaction = manage_context(
                        model_b,
                        messages_b,
                        context_limit=context_limit,
                        reserved_tokens=reserved_tokens,
                        deadline=deadline,
                    )

                    if compaction is not None:
                        trace.append({
                            "turn": state.turn,
                            "agents": ["B"],
                            **compaction,
                        })

                    remaining = deadline - time.monotonic()

                    if remaining <= 0:
                        break

                    raw_b = model_b.generate(messages_b, timeout=remaining)
                    feedback_b = clean_output(raw_b)

                    messages_b.append({
                        "role": "assistant",
                        "content": feedback_b,
                    })

                    trace.append({
                        "turn": state.turn,
                        "agents": ["B"],
                        "role": "assistant",
                        "content": feedback_b,
                        "raw_output": raw_b,
                    })

                    # Send B's feedback to A.
                    message = {
                        "role": "user",
                        "content": A_RETRY_PROMPT.format(feedback=feedback_b),
                    }

                    state.messages.append(message)
                    trace.append({
                        "turn": state.turn,
                        "agents": ["A"],
                        **message,
                    })

                    print(f"\n=== Agent B ===\n{feedback_b}")

                    force_review = False

                    save()
                    continue

            # ---------------------------------------------------------------
            # 3. Execute accepted action
            # ---------------------------------------------------------------

            if time.monotonic() >= deadline:
                break

            observations = []

            try:
                for command in action["commands"]:

                    if time.monotonic() >= deadline:
                        break

                    print(f"\nTerminal > {command['keystrokes'].rstrip()}")

                    output = terminal.run(
                        command["keystrokes"],
                        command["duration"],
                        deadline,
                    )

                    observations.append(
                        f"Command: {command['keystrokes']}\n"
                        f"Terminal output:\n{output}"
                    )

                    print(output[-1800:])

                # Observe terminal if no new command was provided.
                if action["commands"]:
                    state.idle_observations = 0

                elif not action["task_complete"] and time.monotonic() < deadline:

                    output = terminal.observe(1.0, deadline)
                    process = terminal.current_process()

                    if process and process not in SHELL_PROCESSES:
                        state.idle_observations = 0
                        note = f"The terminal is still running: {process}."

                    else:
                        state.idle_observations += 1
                        note = "The terminal is idle."

                        if state.idle_observations >= 3:
                            note += "\n\n" + IDLE_WARNING_PROMPT

                    observations.append(
                        f"{note}\n\nTerminal output:\n{output}"
                    )

            finally:
                # -----------------------------------------------------------
                # 4. Share terminal output with both agents
                # -----------------------------------------------------------

                if observations:
                    terminal_output = (
                        "Terminal execution results:\n\n"
                        + "\n\n".join(observations)
                    )

                    message = {
                        "role": "user",
                        "content": terminal_output,
                    }

                    state.messages.append(message)

                    if collab:
                        messages_b.append(message)

                    # Record full terminal output once.
                    trace.append({
                        "turn": state.turn,
                        "agents": ["A", "B"] if collab else ["A"],
                        "source": "terminal",
                        **message,
                    })

            if time.monotonic() >= deadline:
                break

            # ---------------------------------------------------------------
            # 5. Completion and stop criteria
            # ---------------------------------------------------------------

            if action["task_complete"]:

                if state.pending_completion:
                    state.status = "agent_finished"
                    break

                state.pending_completion = True

                message = {
                    "role": "user",
                    "content": COMPLETION_PROMPT,
                }

                state.messages.append(message)
                trace.append({"turn": state.turn, "agents": ["A"], **message})

            else:
                state.pending_completion = False

            if state.idle_observations >= MAX_IDLE_OBSERVATIONS:
                state.status = "stalled"
                break

            force_review = force_collab and not action["task_complete"]

            save()

    except KeyboardInterrupt:
        state.status = "interrupted"
        raise

    except Exception as exc:
        state.status = "error"
        state.error = f"{type(exc).__name__}: {exc}"

        print(f"Agent error: {state.error}")

    finally:
        if state.status == "running":
            state.status = "timeout"

        save()

    return {
        "status": state.status,
        "error": state.error,
        "turns": state.turn,
        "time_taken": state.time_taken,
    }
