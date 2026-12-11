"""Two-agent proposal/review loop for terminal tasks."""

import json
import time
from pathlib import Path

from .agent import (
    ACTION_FORMAT,
    MAX_FEEDBACK_CHARS,
    AgentState,
    Model,
    Terminal,
    clean_output,
    parsed_to_action,
    visible_with_parsed_action,
)
from .json_parser import TerminusJSONParser
from .summarize import manage_context



MAIN_AGENT_SYSTEM_PROMPT = f"""You are the main terminal agent solving a Linux task with help from Agent B.

{ACTION_FORMAT}

Rules:
- You may include multiple commands.
- The terminal is persistent across turns.
- Working directories and environment variables persist.
- Processes can continue running between turns.
- duration is how long to wait before capturing output.
- duration is NOT a command timeout.
- You can return an empty commands list to observe a running process.
- Use \"C-c\" to interrupt a running process.
- Do not inspect hidden benchmark tests or reference solutions.
- Mark task_complete true only when you believe the task is solved.

Collaboration rules:
- Set \"discuss\": true when you want Agent B to review your reasoning or proposed
  commands. Those commands will not be executed.
- Set \"discuss\": false when you are ready for your commands to be executed.
- Only commands in a response with \"discuss\": false will be executed.
- Agent B will provide plain-text feedback after responses with \"discuss\": true.
- After considering that feedback, you may continue discussing or set \"discuss\"
  to false.

Commands must end with a newline.
"""


COLLABORATOR_SYSTEM_PROMPT = """You are Agent B, a careful reviewer assisting a main terminal agent.

The main agent is solving the task in a persistent Linux terminal. You receive
the task description, the main agent's proposed action before it is executed,
and the visible discussion history. You do not control the terminal and your
feedback is advisory: it will be sent back to Agent A before execution.

Review the proposed action in plain text. Check the task requirements, command
syntax, assumptions, formatting, safety, and whether the action is likely to
produce a verifiable solution. Explain specific problems and concrete fixes.
If the proposal is sound, say why. Never output an action JSON object and do
not pretend that you executed any command.
"""

def run_collaborative_agents(
    model_a: Model,
    model_b: Model,
    terminal: Terminal,
    instruction: str,
    timeout_sec: float,
    output_path: Path,
    max_turns: int | None = None,
    context_limit: int = 8192,
    seed: int = 0,
    force_collab: bool = False,
) -> dict:
    """Run asymmetric collaboration until A chooses a command or the deadline expires."""
    del seed  # Collaboration length is chosen by A; deadline is the only cap.
    parser = TerminusJSONParser()
    deadline = time.monotonic() + timeout_sec
    status, error = "timeout", None
    turns = 0
    action_rounds = 0
    state_a = AgentState(messages=[
        {"role": "system", "content": MAIN_AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Task description:\n{instruction}\n\n"
            "You may ask Agent B for feedback on your proposed action by "
            "setting `discuss` to true. This is useful when you are uncertain "
            "about the task, your interpretation, command syntax, or whether "
            "the action will satisfy the verifier. Agent B will review the "
            "proposed action before it is executed. If you are confident that "
            "the action is correct, you may set `discuss` to false and the "
            "commands will be executed immediately.\n\n"
            "Begin by proposing your next terminal action."
        )},
    ])
    state_b = AgentState(messages=[
        {"role": "system", "content": COLLABORATOR_SYSTEM_PROMPT},
        {"role": "user", "content": f"Task description:\n{instruction}"},
    ])
    trace: list[dict] = []
    current_command: dict | None = None
    pending_completion = False
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def generate(model: Model, messages: list[dict]) -> str:
        nonlocal turns
        remaining = max(1.0, deadline - time.monotonic() - 1.0)
        raw = model.generate(messages, remaining)
        turns += 1
        return raw

    def prepare(state: AgentState, model: Model) -> list[dict]:
        state.messages = manage_context(
            model,
            state.messages,
            context_limit=context_limit,
        )
        return state.messages

    def save() -> None:
        output_path.write_text(json.dumps({
            "status": status,
            "error": error,
            "turns": turns,
            "initial_command": current_command,
            "rounds": trace,
            "agent_a": {"messages": state_a.messages},
            "agent_b": {"messages": state_b.messages},
        }, indent=2), encoding="utf-8")

    try:
        while time.monotonic() < deadline:
            if max_turns is not None and action_rounds >= max_turns:
                status = "max_turns"
                break

            # A proposes the command that would be executed after collaboration.
            raw_initial = generate(model_a, prepare(state_a, model_a))
            # removes <think>...</think> content
            visible_initial = clean_output(raw_initial)
            # parses the original raw response, including any JSON that may have appeared inside the <think> block
            parsed_initial = parser.parse_response(raw_initial)
            if parsed_initial.error:
                state_a.messages.append({"role": "assistant", "content": visible_initial})
                state_a.messages.append({"role": "user", "content": f"Invalid command: {parsed_initial.error}. Return valid JSON."})
                save()
                continue
            # cleans the visible output to include any JSON that was parsed from the <think> block
            visible_initial = visible_with_parsed_action(visible_initial, parsed_initial)
            current_command = parsed_to_action(parsed_initial)
            state_a.messages.append({"role": "assistant", "content": visible_initial})

            collaboration = {
                "initial_visible_output": visible_initial, # this contains either output outside think tokens, OR, if json was only inside think, it contains json from inside think tokens
                "initial_command": current_command, # parsed json
                "feedback_rounds": [],
            }
            current_proposal = visible_initial
            final_command = None
            # In force-collab mode, always obtain one review of the initial
            # proposal. After that first review, Agent A controls whether to
            # continue discussing or execute the action.
            if not parsed_initial.discuss and not force_collab:
                final_command = current_command
                collaboration["final_reasoning"] = visible_initial
                collaboration["final_command"] = final_command
            review_number = 0
            while final_command is None and time.monotonic() < deadline:
                review_number += 1
                b_prompt = "Review the main agent's proposed action. Give clear plain-text feedback about errors, omissions, risks, or useful corrections. Do not output JSON and do not propose an executable command object."
                state_b.messages.append({"role": "user", "content": f"The main agent proposed:\n{current_proposal}\n\n{b_prompt}"})
                raw_b = generate(model_b, prepare(state_b, model_b))
                visible_b = clean_output(raw_b) # again removes <think>...</think> content
                item = {"round": review_number, "agent_b_feedback": visible_b}
                state_b.messages.append({"role": "assistant", "content": visible_b})
                a_prompt = (
                    "COLLABORATOR B'S FEEDBACK:\n"
                    f"{visible_b}\n\n"
                    "IMPORTANT: The proposed commands have NOT been executed yet. "
                    "Regenerate the complete command list you want the terminal to run "
                    "after considering this feedback."
                )
                state_a.messages.append({"role": "user", "content": a_prompt})
                raw_a = generate(model_a, prepare(state_a, model_a))
                visible_a = clean_output(raw_a)
                parsed_a = parser.parse_response(raw_a)
                if not parsed_a.error:
                    visible_a = visible_with_parsed_action(visible_a, parsed_a)
                    current_proposal = visible_a
                item["agent_a_response"] = visible_a
                item["agent_a_discuss"] = parsed_a.discuss if not parsed_a.error else None
                if parsed_a.error:
                    item["agent_a_parse_error"] = parsed_a.error
                state_a.messages.append({"role": "assistant", "content": visible_a})
                if parsed_a.error:
                    state_a.messages.append({
                        "role": "user",
                        "content": (
                            "Your response could not be used. "
                            f"{parsed_a.error}\n\n"
                            f"Return exactly one JSON object using this format:\n{ACTION_FORMAT}"
                        ),
                    })
                collaboration["feedback_rounds"].append(item)
                if not parsed_a.error and not parsed_a.discuss:
                    final_command = parsed_to_action(parsed_a)
                    # After feedback, the model sometimes reports success with
                    # task_complete=true but returns no commands, despite the
                    # reviewed proposal never having run. Execute that pending
                    # proposal instead and allow a later turn to verify it.
                    if (not pending_completion and not final_command.get("commands")
                            and current_command.get("commands")):
                        final_command = dict(current_command)
                        final_command["task_complete"] = False
                    collaboration["final_reasoning"] = visible_a
                    collaboration["final_command"] = final_command
                    break

            if final_command is None:
                final_prompt = "Collaboration is now complete. Provide your final reasoning followed by an executable terminal action using the JSON format from your system instructions. Set discuss to false. Do not execute it yet."
                state_a.messages.append({"role": "user", "content": final_prompt})
                raw_final = generate(model_a, prepare(state_a, model_a))
                visible_final = clean_output(raw_final)
                parsed_final = parser.parse_response(raw_final)
                if parsed_final.error:
                    collaboration["final_visible_output"] = visible_final
                    collaboration["final_parse_error"] = parsed_final.error
                    trace.append(collaboration)
                    save()
                    continue
                visible_final = visible_with_parsed_action(visible_final, parsed_final)
                final_command = parsed_to_action(parsed_final)
                collaboration["final_reasoning"] = visible_final
                collaboration["final_command"] = final_command

            observations = []
            for command in final_command["commands"]:
                if time.monotonic() >= deadline:
                    break
                output = terminal.run(command["keystrokes"], float(command.get("duration", 1.0)), deadline)
                observations.append({"command": command["keystrokes"], "output": output})
            collaboration["execution"] = {"commands": observations}
            trace.append(collaboration)
            action_rounds += 1
            save()
            if final_command.get("task_complete"):
                if pending_completion:
                    status = "agent_finished"
                    break

                # Require a separate confirmation turn before grading. This
                # mirrors the regular agent harness and gives the model a
                # chance to react to the terminal output it just produced.
                pending_completion = True
                verification_prompt = (
                    "Are you sure you want to mark the task as complete? "
                    "This will trigger grading and you will not be able to "
                    "make further corrections. If you are sure, return a "
                    "JSON response with task_complete: true again. If not, "
                    "provide the corrective commands."
                )
                if observations:
                    verification_prompt += (
                        "\n\nThe output from your completion turn was:\n"
                        + "\n\n".join(
                            f"Command: {obs['command']}\nTerminal:\n{obs['output']}"
                            for obs in observations
                        )[-30000:]
                    )
                state_a.messages.append({"role": "user", "content": verification_prompt})
                state_b.messages.append({
                    "role": "user",
                    "content": "The main agent proposed completion. Review the terminal output and identify any remaining issue before it confirms completion.\n\n"
                    + verification_prompt,
                })
                continue

            pending_completion = False

            feedback = "\n\n".join(f"Command: {x['command']}\nTerminal:\n{x['output']}" for x in observations)
            state_a.messages.append({"role": "user", "content": f"Terminal feedback from your executed command:\n{feedback}"[-MAX_FEEDBACK_CHARS:]})
            state_b.messages.append({"role": "user", "content": f"New terminal information:\n{feedback}"[-MAX_FEEDBACK_CHARS:]})
        else:
            status = "timeout"
    except Exception as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
    finally:
        save()
    return {"status": status, "error": error, "turns": turns, "rounds": action_rounds}
