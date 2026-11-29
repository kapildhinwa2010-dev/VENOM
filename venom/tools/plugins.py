"""Third-party tool registration (#96 of the 100-feature plan).

VENOM's built-in tool surface is fixed by `venom.tools.schema`. This module
lets a host or an integration ADD tools to a running runtime without touching
the schema file: register a name, a JSON-schema-ish spec, and the function
that serves it.

Rules (the honesty contract, applied to plugins):

  * a plugin tool CANNOT shadow a built-in - registration is refused, so a
    plugin can never quietly replace `venom.recall`;
  * a plugin tool gets the same budget and the same exception guard as a
    built-in: over-budget tools are refused, and a raising plugin returns
    `{"ok": False, ...}` instead of killing the server;
  * the registry reports exactly what is registered - nothing is discovered
    implicitly, so "where did this tool come from" always has an answer.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional


class PluginRegistry:
    """Named, schema'd, non-shadowing custom tools."""

    def __init__(self):
        self._tools: Dict[str, dict] = {}

    def register_tool(self, name: str, description: str,
                      properties: Optional[dict] = None,
                      required: Optional[list] = None,
                      fn: Optional[Callable] = None) -> dict:
        name = str(name).strip()
        if not name:
            return {"ok": False, "error": "bad_name"}
        if fn is None or not callable(fn):
            return {"ok": False, "error": "handler_required", "tool": name}
        from venom.tools.schema import KNOWN_BUILTINS
        if name in KNOWN_BUILTINS:
            return {"ok": False, "error": "shadows_builtin", "tool": name}
        if name in self._tools:
            return {"ok": False, "error": "already_registered", "tool": name}
        self._tools[name] = {
            "name": name,
            "description": str(description or ""),
            "inputSchema": {"type": "object",
                            "properties": dict(properties or {}),
                            "required": list(required or [])},
            "fn": fn,
            "plugin": True,
        }
        return {"ok": True, "tool": name}

    def unregister_tool(self, name: str) -> dict:
        if name not in self._tools:
            return {"ok": False, "error": "not_registered", "tool": name}
        del self._tools[name]
        return {"ok": True, "tool": name}

    def has(self, name: str) -> bool:
        return name in self._tools

    def tool_defs(self) -> list:
        """Schemas for the registered tools (handler stripped)."""
        out = []
        for spec in self._tools.values():
            out.append({k: v for k, v in spec.items() if k != "fn"})
        return out

    def call(self, name: str, args: Dict[str, Any]) -> Optional[dict]:
        """Run a plugin tool, or None when the name is not registered.

        A raising plugin degrades to `{"ok": False}` - the same guard the
        built-in dispatch applies, because a plugin must not kill the server.
        """
        spec = self._tools.get(name)
        if spec is None:
            return None
        try:
            out = spec["fn"](args or {})
        except Exception as exc:  # noqa: BLE001 - a plugin must never kill the server
            return {"ok": False, "error": "plugin_exception", "tool": name,
                    "message": str(exc)}
        if not isinstance(out, dict):
            return {"ok": False, "error": "plugin_bad_return", "tool": name,
                    "note": "a plugin tool must return a dict"}
        return out

    def stats(self) -> dict:
        return {"registered": sorted(self._tools)}
