
"""Reusable JSON-command terminal agent."""

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .json_parser import TerminusJSONParser
from .summarize import manage_context


MAX_IDLE_OBSERVATIONS = 10
MAX_FEEDBACK_CHARS = 30_000
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_output(raw: str) -> str:
    """Remove private reasoning blocks before storing model output in context."""
    visible = THINK_BLOCK_RE.sub("", raw)
    if "</think>" in visible:
        visible = visible.rsplit("</think>", 1)[1]
    if "<think>" in visible:
        visible = visible.split("<think>", 1)[0]
    return visible.strip()


ACTION_FORMAT = """Return exactly one JSON object in this shape:
{
  "analysis": "What you learned",
  "plan": "What you will do next",
  "discuss": "Whether you want to ask for feedback",
  "commands": [
    {"keystrokes": "pwd\\n", "duration": 1.0}
  ],
  "task_complete": false
}

Commands must end with a newline.
"""


SYSTEM_PROMPT = f"""You are a terminal agent solving a Linux task.

{ACTION_FORMAT}

Rules:
- You may include multiple commands.
- The terminal is persistent across turns.
- Working directories and environment variables persist.
- Processes can continue running between turns.
- duration is how long to wait before capturing output.
- duration is NOT a command timeout.
- You can return an empty commands list to observe a running process.
- Use "C-c" to interrupt a running command.
- Do not inspect hidden benchmark tests or reference solutions.
- Mark task_complete true only when you believe the task is solved.
"""


class Model(Protocol):
    def generate(
        self,
        messages: list[dict],
        timeout: float,
    ) -> str: ...


class Terminal(Protocol):
    def run(
        self,
        keystrokes: str,
        duration: float,
        deadline: float,
    ) -> str: ...

    def observe(
        self,
        duration: float,
        deadline: float,
    ) -> str: ...

    def current_process(self) -> str: ...


@dataclass
class AgentState:
    """Mutable state for one running terminal agent.
    """

    messages: list[dict]
    collaborator_messages: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    status: str = "timeout"
    error: str | None = None
    turn: int = 0
    pending_completion: bool = False
    idle_observations: int = 0


def parsed_to_action(parsed) -> dict:
    """Convert a parsed model response into the runner's action structure."""
    return {
        "analysis": parsed.analysis,
        "plan": parsed.plan,
        "discuss": parsed.discuss,
        "commands": [
            {"keystrokes": command.keystrokes, "duration": command.duration}
            for command in parsed.commands
        ],
        "task_complete": parsed.task_complete,
    }


def visible_with_parsed_action(visible: str, parsed) -> str:
    """Keep a parsed action visible when it was found only in private reasoning."""
    if "{" in visible:
        return visible
    action_json = json.dumps(parsed_to_action(parsed), indent=2)
    return f"{visible}\n\nExtracted action:\n{action_json}".strip()


def run_agent(
    model: Model,
    terminal: Terminal,
    instruction: str,
    timeout_sec: float,
    output_path: Path,
    max_turns: int | None = None,
    context_limit: int = 8192,
) -> dict:
    """Run agent until completion, deadline, or optional turn limit."""

    deadline = time.monotonic() + timeout_sec

    state = AgentState(messages=[
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                f"Task description:\n{instruction}\n\n"
                "You have a running Linux terminal. Begin."
            ),
        },
    ])
    parser = TerminusJSONParser()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        """Save trajectory, including partial runs."""

        data = {
            "status": state.status,
            "error": state.error,
            "turns": state.turn,
            "messages": state.messages,
            "trace": state.trace,
        }

        temp_path = output_path.with_suffix(".tmp")

        temp_path.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )

        temp_path.replace(output_path)

    try:
        while time.monotonic() < deadline:

            # Optional debug limit. Normally None.
            if max_turns is not None and state.turn >= max_turns:
                state.status = "max_turns"
                break

            remaining = deadline - time.monotonic()

            if remaining <= 0:
                break

            state.turn += 1

            print(
                f"\n=== Agent turn {state.turn} "
                f"| {remaining:.0f}s remaining ===",
                flush=True,
            )

            state.messages = manage_context(
                model,
                state.messages,
                context_limit=context_limit,
            )

            # 1. Ask the LLM for its next action.
            raw = model.generate(
                state.messages,
                # Leave time for the agent loop to record the result and
                # cleanly stop after a model request returns.
                timeout=max(1.0, remaining - 60.0),
            )
            visible = clean_output(raw)

            state.messages.append({
                "role": "assistant",
                "content": visible,
            })

            print(f"\nAgent:\n{visible}", flush=True)

            # 2. Parse the action.
            parsed = parser.parse_response(raw)

            if parsed.error:
                feedback = (
                    "Your response could not be used as a terminal action.\n\n"
                    f"{parsed.error}\n\n"
                    "Return only the corrected JSON object."
                )

                state.trace.append({
                    "turn": state.turn,
                    "output": visible,
                    "error": feedback,
                })

                state.messages.append({
                    "role": "user",
                    "content": feedback,
                })

                save()
                continue

            visible = visible_with_parsed_action(visible, parsed)
            state.messages[-1]["content"] = visible
            action = parsed_to_action(parsed)

            if parsed.warning:
                state.messages.append({
                    "role": "user",
                    "content": (
                        "Parser warnings; the action was accepted:\n"
                        + parsed.warning
                    ),
                })

            # 3. Execute commands in the provided terminal.
            observations = []

            for command in action["commands"]:

                if time.monotonic() >= deadline:
                    break

                keystrokes = command["keystrokes"]
                duration = float(command.get("duration", 1.0))

                print(
                    f"\nTerminal > {keystrokes.rstrip()}",
                    flush=True,
                )

                output = terminal.run(
                    keystrokes,
                    duration,
                    deadline,
                )

                observations.append({
                    "command": keystrokes,
                    "output": output,
                })

                print(output[-1800:], flush=True)

            # 4. Record this agent turn.
            state.trace.append({
                "turn": state.turn,
                "output": visible,
                "observations": observations,
            })

            # 5. Check whether agent says it's finished.
            if action["task_complete"]:
                if state.pending_completion:
                    state.status = "agent_finished"
                    save()
                    break

                # Require a separate confirmation turn. This gives the model
                # a final chance to reconsider before grading.
                state.pending_completion = True

                verification_prompt = (
                    "Are you sure you want to mark the task as complete? "
                    "This will trigger your solution to be graded and you "
                    "will not be able to make further corrections. If you want to mark it as complete, "
                    "include task_complete: true in your JSON response again."
                )

                if observations:
                    verification_prompt += (
                        "\n\nThe output from your completion turn was:\n"
                        + "\n\n".join(
                            f"Command: {obs['command']}\n"
                            f"Terminal:\n{obs['output']}"
                            for obs in observations
                        )[-30000:]
                    )

                state.messages.append({
                    "role": "user",
                    "content": verification_prompt,
                })
                save()
                continue

            # If the model reopens the task during verification, normal agent
            # execution resumes and a later completion signal will require a
            # fresh confirmation turn.
            state.pending_completion = False

            if action["commands"]:
                state.idle_observations = 0

            # 6. Return observations to the model.
            if observations:
                feedback = "\n\n".join(
                    f"Command: {obs['command']}\n"
                    f"Terminal:\n{obs['output']}"
                    for obs in observations
                )
            else:
                process = terminal.current_process()
                output = terminal.observe(1.0, deadline)
                shell_processes = {
                    "bash", "sh", "dash", "zsh", "fish", "ash", "ksh",
                }

                if process and process not in shell_processes:
                    state.idle_observations = 0
                    process_note = (
                        f"The terminal is still running: {process}. "
                        "Continue waiting or interrupt it if necessary."
                    )
                else:
                    state.idle_observations += 1
                    process_note = (
                        "The terminal is idle; no command is currently running."
                    )

                    if state.idle_observations >= 3:
                        process_note += (
                            " This is the third consecutive idle observation. "
                            "Continue with a diagnostic command or mark the "
                            "task complete; do not wait again without a reason."
                        )

                feedback = (
                    f"{process_note}\n\n"
                    "Terminal output (no new command):\n"
                    + output
                )

                if state.idle_observations >= MAX_IDLE_OBSERVATIONS:
                    state.status = "stalled"
                    state.messages.append({
                        "role": "user",
                        "content": feedback,
                    })
                    save()
                    break

            state.messages.append({
                "role": "user",
                "content": feedback[-MAX_FEEDBACK_CHARS:],
            })

            save()

    except KeyboardInterrupt:
        state.status = "interrupted"
        raise

    except Exception as exc:
        state.status = "error"
        state.error = f"{type(exc).__name__}: {exc}"
        print(f"Agent error: {state.error}", flush=True)

    finally:
        save()

    return {
        "status": state.status,
        "error": state.error,
        "turns": state.turn,
    }
