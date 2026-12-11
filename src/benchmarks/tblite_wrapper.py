
"""Run one or all OpenThoughts-TBLite tasks.

OpenRouter, single agent:

    OPENROUTER_API_KEY=... uv run python src/benchmarks/tblite_wrapper.py \
        --all \
        --model nvidia/nemotron-3-nano-30b-a3b \
        --base-url https://openrouter.ai/api/v1

OpenRouter, collaborative agents:

    OPENROUTER_API_KEY=... uv run python src/benchmarks/tblite_wrapper.py \
        --all \
        --collaborative \
        --model nvidia/nemotron-3-nano-30b-a3b \
        --base-url https://openrouter.ai/api/v1

Local vLLM, single agent:

    uv run python src/benchmarks/tblite_wrapper.py \
        --all \
        --model Qwen/Qwen3-8B \
        --base-url http://127.0.0.1:8000/v1

Local vLLM, collaborative agents:

    uv run python src/benchmarks/tblite_wrapper.py \
        --all \
        --collaborative \
        --model Qwen/Qwen3-8B \
        --base-url http://127.0.0.1:8000/v1

OpenRouter, collaborative agents with one mandatory review:

    OPENROUTER_API_KEY=... uv run python src/benchmarks/tblite_wrapper.py \
        --all \
        --collaborative \
        --force-collab \
        --model nvidia/nemotron-3-nano-30b-a3b \
        --base-url https://openrouter.ai/api/v1

Useful options:

    --repo PATH       Task repository (default: OpenThoughts-TBLite)
    --base-url URL    OpenAI-compatible endpoint (local vLLM or OpenRouter)
    --max-turns N     Limit agent turns for debugging
    --context-limit N Model context limit in tokens (default: 8192)

Output layout:

    runs/tblite/
    ├── <model>_single/              Single-agent attempts
    │   └── <task>-<run-id>/
    ├── <model>_collab/              Collaborative attempts
    │   └── <task>-<run-id>/
    │   ├── build.log                Docker image build output
    │   ├── trajectory.json          Agent messages, commands, and observations
    │   ├── verifier.log             Hidden verifier stdout/stderr
    │   ├── result.json              Final result for this task
    │   └── ...                      Other files produced by future tooling
    └── batch-<batch-id>/            Created only when --all is used
        └── summary.json             Aggregate metrics and all task results

The batch summary keeps each task's result, including its individual
``run_dir``. Individual task artifacts remain in their own directories even
when another task fails.
"""

import argparse
import json
import re
import sys
import tomllib
import uuid
from pathlib import Path


# Allow imports from src/harness without packaging the project.
sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent),
)

from harness.agent import run_agent
from harness.docker import DockerSandbox, TmuxTerminal, host_run
from harness.model import VLLMModel


def experiment_dir(args: argparse.Namespace) -> Path:
    """Return a stable model-and-mode directory under the requested output root."""
    model_name = args.model.rsplit("/", 1)[-1]
    model_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", model_name)
    if args.collaborative:
        mode = "collab_force" if args.force_collab else "collab"
    else:
        mode = "single"
    return args.output_dir / f"{model_name}_{mode}"


def verify(
    sandbox: DockerSandbox,
    task: Path,
    timeout: float,
    run_dir: Path,
) -> dict:
    """Run hidden tests after the agent has finished."""

    tests = task / "tests"

    if not (tests / "test.sh").is_file():
        return {
            "reward": None,
            "error": "Task has no tests/test.sh",
        }

    # Prepare verifier directories inside the container.
    sandbox.exec(
        "sh", "-lc",
        "mkdir -p /tests /logs/verifier",
        timeout=20,
    )

    # Only NOW do we copy the hidden tests into Docker.
    sandbox.copy_in(
        str(tests) + "/.",
        "/tests/",
    )

    # Execute the verifier script.
    result = host_run(
        [
            "docker", "exec",
            sandbox.name,
            "bash", "/tests/test.sh",
        ],
        timeout=timeout,
    )

    # Save verifier stdout/stderr.
    (run_dir / "verifier.log").write_bytes(
        result.stdout + b"\n" + result.stderr
    )

    # TBLite verifiers write their reward here.
    reward_result = host_run(
        [
            "docker", "exec",
            sandbox.name,
            "sh", "-lc",
            "cat /logs/verifier/reward.txt",
        ],
        timeout=15,
    )

    if reward_result.returncode != 0:
        return {
            "reward": None,
            "exit_code": result.returncode,
            "error": "Verifier did not produce reward.txt",
        }

    try:
        reward = float(
            reward_result.stdout.decode().strip()
        )

    except ValueError:
        return {
            "reward": None,
            "error": "Invalid reward file",
        }

    return {
        "reward": reward,
        "exit_code": result.returncode,
    }


def run_task(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    """Run one task and always write its result.json."""

    # Prevent --task from escaping the repository directory.
    if not args.task or Path(args.task).name != args.task:
        parser.error("--task must be a single directory name")

    # Locate the requested task.
    task = args.repo.resolve() / args.task

    required_files = [
        task / "task.toml",
        task / "instruction.md",
        task / "environment" / "Dockerfile",
    ]

    for required in required_files:
        if not required.exists():
            parser.error(f"Missing {required}")

    # Read task configuration.
    config = tomllib.loads(
        (task / "task.toml").read_text()
    )

    agent_timeout = float(
        config.get("agent", {}).get("timeout_sec", 900)
    )

    build_timeout = float(
        config.get("environment", {}).get("build_timeout_sec", 600)
    )

    verifier_timeout = float(
        config.get("verifier", {}).get("timeout_sec", 900)
    )

    instruction = (
        task / "instruction.md"
    ).read_text(encoding="utf-8")

    # Each attempt gets unique names and a fresh container.
    run_id = uuid.uuid4().hex[:10]

    run_dir = (
        experiment_dir(args)
        / f"{args.task}-{run_id}"
    )

    run_dir.mkdir(parents=True)

    sandbox = DockerSandbox(
        name=f"tblite-{run_id}",
        image=f"tblite-local:{run_id}",
    )

    result = {
        "task": args.task,
        "model": args.model,
        "run_dir": str(run_dir),
        "agent_timeout_sec": agent_timeout,
        "verifier_timeout_sec": verifier_timeout,
        "reward": None,
        "status": "error",
    }

    started = False

    try:
        # 1. Build a clean task image.
        print(
            f"Building image from {task / 'environment'}",
            flush=True,
        )

        sandbox.build(
            task / "environment",
            build_timeout,
            run_dir / "build.log",
        )

        # 2. Start a brand-new container.
        sandbox.start()
        started = True

        # 3. Prepare the persistent terminal.
        print("Starting tmux terminal", flush=True)

        terminal = TmuxTerminal(sandbox)
        terminal.start()

        # 4. Connect to the agent model.
        model = VLLMModel(
            model=args.model,
            base_url=args.base_url,
        )
        model_b = VLLMModel(
            model=args.model_b or args.model,
            base_url=args.base_url_b or args.base_url,
        ) if args.collaborative else None

        # 5. Run agent with task-specific timeout.
        print(
            f"Running {args.task} "
            f"(timeout: {agent_timeout:.0f}s)",
            flush=True,
        )

        if args.collaborative:
            agent_result = run_agent(
                model_a=model,
                model_b=model_b,
                terminal=terminal,
                instruction=instruction,
                timeout_sec=agent_timeout,
                output_path=run_dir / "trajectory.json",
                max_turns=args.max_turns,
                context_limit=args.context_limit,
                force_collab=args.force_collab,
            )
        else:
            agent_result = run_agent(
                model_a=model,
                terminal=terminal,
                instruction=instruction,
                timeout_sec=agent_timeout,
                output_path=run_dir / "trajectory.json",
                max_turns=args.max_turns,
                context_limit=args.context_limit,
            )

        result["status"] = agent_result["status"]
        result["agent"] = agent_result

        # 6. Stop the interactive terminal before verification.
        try:
            sandbox.exec(
                "tmux",
                "kill-session",
                "-t", "agent",
                timeout=15,
            )
        except RuntimeError:
            pass

        # 7. Run the hidden verifier.
        print("Running verifier", flush=True)

        verification = verify(
            sandbox=sandbox,
            task=task,
            timeout=verifier_timeout,
            run_dir=run_dir,
        )

        result["verification"] = verification
        result["reward"] = verification.get("reward")

    except Exception as exc:
        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

        print(
            "Runner error:",
            result["error"],
            flush=True,
        )

    finally:
        # 8. Save result regardless of success or failure.
        (run_dir / "result.json").write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

        # 9. Destroy the disposable task container.
        if started:
            sandbox.cleanup()

        print(
            f"\nSaved results: {run_dir}\n"
            f"Reward: {result['reward']}",
            flush=True,
        )

    return result


def aggregate_results(results: list[dict]) -> dict:
    """Compute aggregate metrics from per-task result dictionaries."""

    rewards = [
        result["reward"]
        for result in results
        if isinstance(result.get("reward"), (int, float))
    ]
    solved = [reward for reward in rewards if reward >= 1.0]
    statuses = {}

    for result in results:
        status = result.get("status", "unknown")
        statuses[status] = statuses.get(status, 0) + 1

    return {
        "tasks_total": len(results),
        "tasks_with_reward": len(rewards),
        "tasks_solved": len(solved),
        "average_reward": sum(rewards) / len(rewards) if rewards else None,
        "min_reward": min(rewards) if rewards else None,
        "max_reward": max(rewards) if rewards else None,
        "status_counts": statuses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo", type=Path, default=Path("OpenThoughts-TBLite")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/tblite"),
        help="Directory for run artifacts (default: runs/tblite)",
    )
    parser.add_argument("--task")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all valid tasks in the repository sequentially",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--collaborative", action="store_true",
        help="Run two agents that review terminal actions before execution",
    )
    parser.add_argument(
        "--force-collab", action="store_true",
        help="Require one Agent B review of each initial proposal before execution",
    )
    parser.add_argument(
        "--model-b", default=None,
        help="Second model (defaults to --model)",
    )
    parser.add_argument(
        "--base-url-b", default=None,
        help="Second model endpoint (defaults to --base-url)",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed for unresolved-disagreement proposal selection",
    )
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000/v1"
    )
    parser.add_argument(
        "--max-turns", type=int, default=None,
        help="Optional debugging limit",
    )
    parser.add_argument(
        "--context-limit", type=int, default=8192,
        help="Model context limit in tokens",
    )
    args = parser.parse_args()

    if args.all and args.task:
        parser.error("use either --task or --all, not both")
    if not args.all and not args.task:
        parser.error("one of --task or --all is required")
    if args.force_collab and not args.collaborative:
        parser.error("--force-collab requires --collaborative")

    if not args.all:
        run_task(args, parser)
        return

    repo = args.repo.resolve()
    tasks = []
    for task in sorted(repo.iterdir()):
        if not task.is_dir():
            continue
        required = [
            task / "task.toml",
            task / "instruction.md",
            task / "environment" / "Dockerfile",
        ]
        if all(path.is_file() for path in required):
            tasks.append(task.name)

    if not tasks:
        parser.error(f"No valid tasks found in {repo}")

    batch_id = uuid.uuid4().hex[:10]
    batch_dir = experiment_dir(args) / f"batch-{batch_id}"
    batch_dir.mkdir(parents=True)

    results = []
    for index, task_name in enumerate(tasks, start=1):
        print(
            f"\n===== Task {index}/{len(tasks)}: {task_name} =====",
            flush=True,
        )
        task_args = argparse.Namespace(**vars(args))
        task_args.task = task_name

        try:
            results.append(run_task(task_args, parser))
        except Exception as exc:
            # run_task normally catches task errors, but keep the batch alive
            # if an unexpected error occurs outside its normal lifecycle.
            results.append({
                "task": task_name,
                "model": args.model,
                "status": "batch_error",
                "reward": None,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"Batch error for {task_name}: {exc}", flush=True)

    summary = {
        "batch_id": batch_id,
        "repo": str(repo),
        "model": args.model,
        "task_count": len(tasks),
        "metrics": aggregate_results(results),
        "results": results,
    }
    summary_path = batch_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved batch summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
