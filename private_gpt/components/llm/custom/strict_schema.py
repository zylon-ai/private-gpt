"""JSON schemas for OpenAI structured outputs."""

from typing import Any


def to_openai_schema(schema: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """The schema to send to OpenAI, and whether it can be sent as strict.

    Strict mode rejects a request unless every object forbids additional
    properties and requires all of its own. Pydantic leaves
    ``additionalProperties`` out, so it is added where that changes nothing
    else. A schema strict mode cannot express (optional properties, free-form
    objects) is returned untouched, to be sent as non-strict.
    """
    if schema.get("type") != "object" or not _strict_compatible(schema):
        return schema, False
    return _forbid_additional(schema), True


def _is_object(node: dict[str, Any]) -> bool:
    return node.get("type") == "object" or isinstance(node.get("properties"), dict)


def _strict_compatible(node: Any) -> bool:
    if isinstance(node, list):
        return all(_strict_compatible(item) for item in node)
    if not isinstance(node, dict):
        return True
    if "allOf" in node or "oneOf" in node or ("$ref" in node and len(node) > 1):
        return False
    if _is_object(node):
        properties = node.get("properties")
        if (
            not properties
            or node.get("additionalProperties", False) is not False
            or set(node.get("required", [])) != set(properties)
        ):
            return False
    return all(_strict_compatible(child) for child in _children(node))


def _children(node: dict[str, Any]) -> list[Any]:
    """The subschemas of a schema node (not its plain values)."""
    children: list[Any] = [
        node[key] for key in ("items", "anyOf") if key in node
    ]
    for key in ("properties", "$defs", "definitions"):
        if isinstance(node.get(key), dict):
            children.extend(node[key].values())
    return children


def _forbid_additional(node: Any) -> Any:
    if isinstance(node, list):
        return [_forbid_additional(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = dict(node)
    for key in ("items", "anyOf"):
        if key in out:
            out[key] = _forbid_additional(out[key])
    for key in ("properties", "$defs", "definitions"):
        if isinstance(out.get(key), dict):
            out[key] = {k: _forbid_additional(v) for k, v in out[key].items()}
    if _is_object(out):
        out["additionalProperties"] = False
    return out
