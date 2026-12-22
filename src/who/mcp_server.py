"""
Standard Model Context Protocol (MCP) Server for who??.
Exposes who?? Cognitive Digital Twin, OSINT & Behavioral Analysis as tools to any AI Agent (Antigravity, Claude Desktop, Cursor, etc.).
Runs over standard JSON-RPC 2.0 stdio transport.
"""

from __future__ import annotations

import copy
import json
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

from who import __version__
from who.agent.sdk import AcademicResearcher, CognitiveTwin, list_targets
from who.config import ProfileSlugCollisionError, settings
from who.utils.logger import get_logger
from who.utils.text_cleaner import sanitize_slug

logger = get_logger("who.mcp")

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "who-twin-mcp"
SERVER_VERSION = __version__

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "who_chat",
        "description": "Chat directly in-character with a target's cognitive digital twin using verified primary memory, behavioral boundaries, and active operational rules.",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name or directory slug of the target profile (e.g. 'target_x').",
                },
                "message": {
                    "type": "string",
                    "description": "User question, statement, or dialogic prompt for the digital twin.",
                },
                "tone": {
                    "type": "string",
                    "enum": ["autodetect", "formal", "informal"],
                    "default": "autodetect",
                    "description": "Dialogue register: 'formal' for keynote/academic, 'informal' for 1-on-1, or 'autodetect'.",
                },
            },
            "required": ["target", "message"],
        },
    },
    {
        "name": "who_simulate",
        "description": "How the person might react to a scenario, written by the AI provider from passages of their own texts; returns the answer and those passages. With monte_carlo=true it asks several times over random samples of the passages and counts the stances. Needs an AI provider; returns status REQUIRES_LLM_PROVIDER without one.",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name or directory slug of the target profile.",
                },
                "scenario": {
                    "type": "string",
                    "description": "Hypothetical proposition or negotiation scenario to simulate.",
                },
                "monte_carlo": {
                    "type": "boolean",
                    "default": False,
                    "description": "Ask several times over random samples of the passages and count the stances.",
                },
                "iterations": {
                    "type": "integer",
                    "default": 25,
                    "description": "Number of samples if monte_carlo is True (at most 20 are run).",
                },
            },
            "required": ["target", "scenario"],
        },
    },
    {
        "name": "who_get_profile",
        "description": "Retrieve target's comprehensive psychometric profile, 5 grand dimensions (Machiavellianism, Need for Closure, Loss Aversion, Affective Volatility, Moral Foundations), active operational rules, and empirical boundaries.",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name or directory slug of the target profile.",
                },
            },
            "required": ["target"],
        },
    },
    {
        "name": "who_explain",
        "description": "Check a claim against the person's own texts. Returns the status, the passages for and against it, and an evidence count (supporting, contradicting, sources, checked_by). Works without an AI provider.",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name or directory slug of the target profile.",
                },
                "claim": {
                    "type": "string",
                    "description": "Statement or claim to verify against the target's primary corpus.",
                },
            },
            "required": ["target", "claim"],
        },
    },
    {
        "name": "who_academic_research",
        "description": "Search peer-reviewed literature across arXiv, PubMed, Semantic Scholar, and Crossref. Evaluates findings using the 0-100 AI Scientific Referee Rigor Index.",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "Academic topic or psychological construct to research.",
                },
                "target": {
                    "type": "string",
                    "description": "Optional target name to associate and optionally ingest literature into.",
                },
                "limit": {
                    "type": "integer",
                    "default": 5,
                    "description": "Maximum number of papers to retrieve.",
                },
                "ingest": {
                    "type": "boolean",
                    "default": False,
                    "description": "Whether to automatically ingest verified papers into the target's academic corpus.",
                },
            },
            "required": ["topic"],
        },
    },
    {
        "name": "who_compose_outreach",
        "description": "Write a message to the person from their own passages, check it and improve it. Needs an AI provider; returns status REQUIRES_LLM_PROVIDER without one.",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name or directory slug of the target profile.",
                },
                "goal": {
                    "type": "string",
                    "description": "Outreach objective (e.g. 'Invite target to keynote speech on consensus protocols').",
                },
                "context": {
                    "type": "string",
                    "description": "Optional background or situational context.",
                },
            },
            "required": ["target", "goal"],
        },
    },
    {
        "name": "who_list_targets",
        "description": "List all profiled individuals and organizations available in the local vault with document counts and readiness status.",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def get_tool_schemas(provider: str = "mcp") -> List[Dict[str, Any]]:
    """Export core Cognitive Digital Twin tool schemas for MCP, OpenAI/ChatGPT, Anthropic/Claude, Gemini, or Ollama/OpenAI-compatible providers."""
    key = str(provider or "mcp").strip().lower()
    if key == "mcp":
        return copy.deepcopy(TOOLS_SCHEMA)
    if key in ("openai", "chatgpt", "ollama", "vllm", "groq", "deepseek", "openrouter", "mistral"):
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": copy.deepcopy(tool["inputSchema"]),
                },
            }
            for tool in TOOLS_SCHEMA
        ]
    if key in ("anthropic", "claude"):
        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": copy.deepcopy(tool["inputSchema"]),
            }
            for tool in TOOLS_SCHEMA
        ]
    if key in ("gemini", "google"):
        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": copy.deepcopy(tool["inputSchema"]),
            }
            for tool in TOOLS_SCHEMA
        ]
    raise ValueError(
        f"Unsupported provider {provider!r}; expected one of 'mcp', 'openai', 'chatgpt', 'anthropic', 'claude', 'gemini', 'google', 'ollama', 'vllm', 'groq', 'deepseek', 'openrouter', 'mistral'."
    )


class MCPServer:
    """Implements standard Model Context Protocol (MCP) over JSON-RPC 2.0 stdio."""

    def __init__(self) -> None:
        self.running = True
        self._twins: Dict[str, Tuple[Tuple[int, int, str], CognitiveTwin]] = {}

    def _get_twin(self, target: str, mode: str = "autodetect") -> CognitiveTwin:
        """Return a session-cached CognitiveTwin for `target`, refreshing automatically if vault files changed."""
        slug = sanitize_slug(target)
        base_dir = settings.profiles_dir / slug
        char_file = base_dir / "vault" / "character.json"
        mindset_file = base_dir / "vault" / "mindset_summary.md"
        char_mtime = char_file.stat().st_mtime_ns if char_file.exists() else 0
        mindset_mtime = mindset_file.stat().st_mtime_ns if mindset_file.exists() else 0
        fingerprint = (char_mtime, mindset_mtime, str(settings.profiles_dir))

        cached = self._twins.get(slug)
        if cached is not None and cached[0] == fingerprint:
            twin = cached[1]
            # Verify canonical identity check still passes for the caller's spelling
            settings.get_target_dirs(target, create=False)
            if mode in ("formal", "informal", "autodetect"):
                twin.mode = mode
                if twin._chat_engine is not None:
                    twin._chat_engine.mode = mode
            return twin

        twin = CognitiveTwin(target, mode=mode)
        self._twins[slug] = (fingerprint, twin)
        return twin

    def run(self) -> None:
        """Main stdio loop reading JSON-RPC requests (supports NDJSON, Content-Length, and UTF-8 BOM)."""
        for stream in (sys.stdin, sys.stdout):
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass

        bin_stdin = getattr(sys.stdin, "buffer", None)
        while self.running:
            try:
                if bin_stdin is not None:
                    raw_line = bin_stdin.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").lstrip("\ufeff").strip()
                else:
                    line = sys.stdin.readline()
                    if not line:
                        break
                    line = line.lstrip("\ufeff").strip()

                if not line:
                    continue

                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1].strip())
                    # Consume any additional framing headers (e.g. Content-Type) until blank separator line
                    while True:
                        if bin_stdin is not None:
                            hdr = bin_stdin.readline().decode("utf-8", errors="replace").strip()
                        else:
                            hdr = sys.stdin.readline().strip()
                        if not hdr:
                            break
                    if bin_stdin is not None:
                        body = bin_stdin.read(length).decode("utf-8", errors="replace")
                    else:
                        body = sys.stdin.read(length)
                    body = body.lstrip("\ufeff").strip()
                    try:
                        req = json.loads(body)
                    except json.JSONDecodeError as exc:
                        self._send_response({
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32700,
                                "message": f"Parse error: {exc}",
                                "data": {"reason_code": "PARSE_ERROR", "message": str(exc)},
                            },
                        })
                        continue
                else:
                    try:
                        req = json.loads(line)
                    except json.JSONDecodeError as exc:
                        self._send_response({
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32700,
                                "message": f"Parse error: {exc}",
                                "data": {"reason_code": "PARSE_ERROR", "message": str(exc)},
                            },
                        })
                        continue

                if not isinstance(req, dict):
                    self._send_response({
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": "Invalid Request: JSON-RPC payload must be an object.",
                            "data": {"reason_code": "INVALID_REQUEST"},
                        },
                    })
                    continue

                response = self.handle_request(req)
                if response is not None:
                    self._send_response(response)
            except Exception as e:
                logger.error(f"MCP server loop error: {e}")

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params", {})

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                    "capabilities": {
                        "tools": {
                            "listChanged": False,
                        },
                    },
                },
            }

        if method in ("notifications/initialized", "initialized"):
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": TOOLS_SCHEMA,
                },
            }

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            try:
                result_content = self.execute_tool(tool_name, arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": result_content if isinstance(result_content, str) else json.dumps(result_content, ensure_ascii=False, indent=2),
                            }
                        ],
                    },
                }
            except ProfileSlugCollisionError as e:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32001,
                        "message": str(e),
                        "data": {"reason_code": "PROFILE_IDENTITY_ERROR", "message": str(e)},
                    },
                }
            except (KeyError, ValueError, TypeError) as e:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": str(e),
                        "data": {"reason_code": "INVALID_PARAMS", "message": str(e)},
                    },
                }
            except FileNotFoundError as e:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32004,
                        "message": str(e),
                        "data": {"reason_code": "NOT_FOUND", "message": str(e)},
                    },
                }
            except Exception as e:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32603,
                        "message": str(e),
                        "data": {"reason_code": "INTERNAL_ERROR", "message": str(e)},
                    },
                }

        if req_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": f"Method '{method}' not found.",
                },
            }
        return None

    @staticmethod
    def _require_arg(name: str, args: Dict[str, Any], key: str) -> Any:
        value = args.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Missing required argument '{key}' for tool '{name}'.")
        return value

    def _get_existing_twin(self, target: str, mode: str = "autodetect") -> CognitiveTwin:
        """Like _get_twin, but refuses targets without a profile instead of answering for an empty persona."""
        dirs = settings.get_target_dirs(target, create=False)
        has_profile = dirs.base_dir.exists() and any(
            p.is_file() for sub in (dirs.raw_data_dir, dirs.vault_dir) if sub.exists() for p in sub.rglob("*")
        )
        if not has_profile:
            raise FileNotFoundError(f"Target profile '{target}' not found in local vault.")
        return self._get_twin(target, mode=mode)

    def execute_tool(self, name: str, args: Dict[str, Any]) -> Any:
        if name == "who_chat":
            target = self._require_arg(name, args, "target")
            message = self._require_arg(name, args, "message")
            tone = args.get("tone", "autodetect")
            twin = self._get_existing_twin(target, mode=tone)
            return twin.chat(message, tone=tone)

        if name == "who_simulate":
            target = self._require_arg(name, args, "target")
            scenario = self._require_arg(name, args, "scenario")
            monte_carlo = bool(args.get("monte_carlo", False))
            twin = self._get_existing_twin(target)
            if monte_carlo:
                iterations = int(args.get("iterations", 25))
                return twin.simulate_monte_carlo(scenario, iterations=iterations)
            return twin.simulate_scenario(scenario)

        if name == "who_get_profile":
            target = self._require_arg(name, args, "target")
            twin = self._get_twin(target)
            return twin.get_profile()

        if name == "who_explain":
            target = self._require_arg(name, args, "target")
            claim = self._require_arg(name, args, "claim")
            twin = self._get_existing_twin(target)
            return twin.explain(claim)

        if name == "who_academic_research":
            topic = self._require_arg(name, args, "topic")
            target = args.get("target")
            limit = int(args.get("limit", 5))
            ingest = bool(args.get("ingest", False))
            researcher = AcademicResearcher(target_name=target)
            res = researcher.research_topic(topic, limit=limit, ingest=ingest)
            if ingest and target:
                self._twins.pop(sanitize_slug(target), None)
            return res

        if name == "who_compose_outreach":
            target = self._require_arg(name, args, "target")
            goal = self._require_arg(name, args, "goal")
            context = args.get("context")
            twin = self._get_existing_twin(target)
            return twin.compose_outreach(goal, context=context)

        if name == "who_list_targets":
            return list_targets()

        raise ValueError(f"Unknown tool name: {name}")

    def dispatch_tool_call(self, name: str, arguments: Union[str, Dict[str, Any]]) -> Any:
        """Dispatch a tool invocation from OpenAI/ChatGPT (JSON str), Claude (dict), Gemini (dict), or MCP."""
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except Exception as exc:
                raise ValueError(f"Invalid JSON tool arguments: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("Tool arguments JSON must decode to an object")
            args = parsed
        elif isinstance(arguments, dict):
            args = arguments
        else:
            raise ValueError(f"Expected dict or JSON str tool arguments, got {type(arguments).__name__}")
        return self.execute_tool(name, args)

    def _send_response(self, response: Dict[str, Any]) -> None:
        payload = json.dumps(response, ensure_ascii=False)
        sys.stdout.write(payload + "\n")
        sys.stdout.flush()


def main() -> None:
    """Run standard stdio MCP Server."""
    server = MCPServer()
    server.run()


if __name__ == "__main__":
    main()
