"""Field grammar shared by the Megatron command and child readers."""
import ast
import re


def _is_top_level_trace_field_boundary(params: str, comma_index: int) -> bool:
    cursor = comma_index + 1
    while cursor < len(params) and params[cursor].isspace():
        cursor += 1
    if cursor >= len(params):
        return False
    if not (params[cursor].isalpha() or params[cursor] == "_"):
        return False

    cursor += 1
    while cursor < len(params) and (params[cursor].isalnum() or params[cursor] == "_"):
        cursor += 1
    while cursor < len(params) and params[cursor].isspace():
        cursor += 1
    return cursor < len(params) and params[cursor] == "="


def split_fields(params: str):
    fields = []
    index = 0
    length = len(params)

    while index < length:
        while index < length and params[index] in {",", " ", "\t", "\n"}:
            index += 1
        if index >= length:
            break

        key_start = index
        while index < length and params[index] != "=":
            index += 1
        if index >= length:
            raise ValueError(f"Malformed Megatron trace field: {params[key_start:]}")

        key = params[key_start:index].strip()
        if not key:
            raise ValueError(f"Empty Megatron trace field key in: {params}")

        index += 1
        value_start = index
        bracket_depth = 0
        brace_depth = 0
        paren_depth = 0
        quote_char = None

        while index < length:
            char = params[index]
            if quote_char is not None:
                if char == "\\":
                    index += 2
                    continue
                if char == quote_char:
                    quote_char = None
                index += 1
                continue

            if char in {"'", '"'}:
                quote_char = char
                index += 1
                continue

            if char == "[":
                bracket_depth += 1
            elif char == "]":
                bracket_depth -= 1
            elif char == "{":
                brace_depth += 1
            elif char == "}":
                brace_depth -= 1
            elif char == "(":
                paren_depth += 1
            elif char == ")":
                paren_depth -= 1
            elif (
                char == ","
                and bracket_depth == 0
                and brace_depth == 0
                and paren_depth == 0
                and _is_top_level_trace_field_boundary(params, index)
            ):
                break

            index += 1

        value = params[value_start:index].strip()
        fields.append((key, value))

        if index < length and params[index] == ",":
            index += 1

    return fields


def trace_value(raw_value: str):
    value = raw_value.strip()
    if value == "None":
        return None
    if value == "True":
        return True
    if value == "False":
        return False

    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?(?:\d+\.\d*|\d*\.\d+)(?:[eE][+-]?\d+)?", value):
        return float(value)

    if (
        (value.startswith("[") and value.endswith("]"))
        or (value.startswith("{") and value.endswith("}"))
        or (value.startswith("(") and value.endswith(")"))
        or (value.startswith("\"") and value.endswith("\""))
        or (value.startswith("'") and value.endswith("'"))
    ):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value

    return value


def parse_megatron_cmd(cmd, rank=None):
    cmd_name, params = cmd.split("(", 1)
    params = params.rstrip(")")
    kwargs = {}

    for key, value in split_fields(params):
        if key in kwargs:
            raise ValueError(f'Rank {rank} parent {cmd_name}: duplicate command field {key}')
        kwargs[key] = trace_value(value)

    return cmd_name.strip(), kwargs
