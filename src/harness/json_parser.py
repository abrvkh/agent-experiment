"""Terminus-style parser for terminal-agent JSON responses."""

import json
import re
from dataclasses import dataclass


@dataclass
class ParsedCommand:
    keystrokes: str
    duration: float


@dataclass
class ParseResult:
    commands: list[ParsedCommand]
    task_complete: bool
    error: str = ""
    warning: str = ""
    analysis: str = ""
    plan: str = ""
    discuss: bool = False


class TerminusJSONParser:
    required_fields = ("analysis", "plan", "commands")

    def parse_response(self, response: str) -> ParseResult:
        result = self._try_parse(response)
        if not result.error:
            return result
        for name, fix in (
            ("added missing closing braces", self._fix_incomplete_json),
            ("extracted JSON from mixed content", self._fix_mixed_content),
        ):
            corrected, changed = fix(response, result.error)
            if changed:
                corrected_result = self._try_parse(corrected)
                if not corrected_result.error:
                    corrected_result.warning = self._combine_warnings(
                        f"AUTO-CORRECTED: {name}; fix this in future responses.",
                        corrected_result.warning,
                    )
                    return corrected_result
        return result

    def _try_parse(self, response: str) -> ParseResult:
        json_content, warnings = self._extract_json(response)
        if not json_content:
            return ParseResult([], False, "No valid JSON object found", self._warnings(warnings))
        try:
            data = json.loads(json_content)
        except json.JSONDecodeError as exc:
            return ParseResult([], False, f"Invalid JSON: {exc}", self._warnings(warnings))
        if not isinstance(data, dict):
            return ParseResult([], False, "Response must be a JSON object", self._warnings(warnings))

        missing = [field for field in self.required_fields if field not in data]
        if missing:
            return ParseResult([], False, f"Missing required fields: {', '.join(missing)}", self._warnings(warnings))
        if not isinstance(data["commands"], list):
            return ParseResult([], False, "Field 'commands' must be an array", self._warnings(warnings))

        if not isinstance(data.get("analysis", ""), str):
            warnings.append("Field 'analysis' should be a string")
        if not isinstance(data.get("plan", ""), str):
            warnings.append("Field 'plan' should be a string")

        complete = data.get("task_complete", False)
        if isinstance(complete, str):
            complete = complete.lower() in ("true", "1", "yes")
            warnings.append("Field 'task_complete' was supplied as a string")
        elif not isinstance(complete, bool):
            warnings.append("Field 'task_complete' should be boolean; using false")
            complete = False

        discuss = data.get("discuss", False)
        if isinstance(discuss, str):
            discuss = discuss.lower() in ("true", "1", "yes")
            warnings.append("Field 'discuss' was supplied as a string")
        elif not isinstance(discuss, bool):
            warnings.append("Field 'discuss' should be boolean; using false")
            discuss = False

        commands = []
        for index, item in enumerate(data["commands"]):
            if not isinstance(item, dict):
                return ParseResult([], bool(complete), f"Command {index + 1} must be an object", self._warnings(warnings))
            if "keystrokes" not in item:
                return ParseResult([], bool(complete), f"Command {index + 1} missing required 'keystrokes' field", self._warnings(warnings))
            keys = item["keystrokes"]
            if not isinstance(keys, str):
                return ParseResult([], bool(complete), f"Command {index + 1} 'keystrokes' must be a string", self._warnings(warnings))

            duration = item.get("duration", 1.0)
            if "duration" not in item:
                warnings.append(f"Command {index + 1}: missing duration; using 1.0")
            elif isinstance(duration, bool) or not isinstance(duration, (int, float)):
                warnings.append(f"Command {index + 1}: invalid duration; using 1.0")
                duration = 1.0
            unknown = set(item) - {"keystrokes", "duration"}
            if unknown:
                warnings.append(f"Command {index + 1}: unknown fields: {', '.join(sorted(unknown))}")
            if keys and keys.rstrip("\n") not in ("C-c", "C-d") and not keys.endswith("\n"):
                keys += "\n"
                warnings.append(f"Command {index + 1}: appended missing trailing newline")
            commands.append(ParsedCommand(keys, float(duration)))

        return ParseResult(
            commands, bool(complete), warning=self._warnings(warnings),
            analysis=str(data.get("analysis", "")), plan=str(data.get("plan", "")),
            discuss=bool(discuss),
        )

    def _extract_json(self, response: str) -> tuple[str, list[str]]:
        warnings = []
        start = end = -1
        depth = 0
        in_string = escaped = False
        for index, char in enumerate(response):
            if escaped:
                escaped = False
                continue
            if char == "\\" and in_string:
                escaped = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                if depth == 0:
                    start = index
                depth += 1
            elif char == "}" and depth:
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if start < 0 or end < 0:
            return "", ["No valid JSON object found"]
        if response[:start].strip():
            warnings.append("Extra text detected before JSON object")
        if response[end:].strip():
            warnings.append("Extra text detected after JSON object")
        return response[start:end], warnings

    def _fix_incomplete_json(self, response: str, error: str) -> tuple[str, bool]:
        if any(word in error for word in ("Invalid JSON", "Expecting", "Unterminated")):
            missing = response.count("{") - response.count("}")
            if missing > 0:
                return response + ("}" * missing), True
        return response, False

    def _fix_mixed_content(self, response: str, error: str) -> tuple[str, bool]:
        for match in re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", response, re.DOTALL):
            try:
                json.loads(match)
                return match, True
            except json.JSONDecodeError:
                pass
        return response, False

    @staticmethod
    def _warnings(warnings: list[str]) -> str:
        return "\n".join(f"- {warning}" for warning in warnings)

    @staticmethod
    def _combine_warnings(first: str, second: str) -> str:
        return "\n".join(value for value in (first, second) if value)
