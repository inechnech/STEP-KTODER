import sys
sys.set_int_max_str_digits(0)

import argparse
import ast
import json
import os
import re
import textwrap
import multiprocessing as mp
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict, Counter

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from tqdm import tqdm
from datasets import load_from_disk


@dataclass
class GenerationConfig:
    model_name: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
    temperature: float = 0.3
    top_p: float = 0.95
    max_tokens: int = 512
    seed: int = 42
    batch_size: int = 16
    checkpoint_every: int = 1

    tensor_parallel_size: int = 2
    gpu_memory_utilization: float = 0.90
    dtype: str = "float16"

    max_model_len: int = 4096
    prompt_margin: int = 256

    exec_timeout: int = 10
    max_cases_per_step: int = 6


# Skip ONLY true entrypoints / constructors
SKIP_FUNCTION_NAMES = {"main", "__main__", "__starting_point", "__init__"}

# Regex for I/O glue detection
_IO_GLUE_RE = re.compile(r"\binput\s*\(|\bprint\s*\(|\bsys\.(stdin|stdout)\b|\bos\.(read|write)\b")


# =============================================================================
# Utilities: code extraction / normalization
# =============================================================================

def safe_json_loads(x: Any) -> Any:
    """Parsing for JSON / JSON-like fragments.

    We see a lot of "almost JSON" from LLMs (single quotes, trailing commas, etc.).
    Strategy:
      1) strict json.loads
      2) json.loads on a lightly cleaned string (strip comments, remove trailing commas)
      3) ast.literal_eval as a fallback for Python-literal dict/list (safe, non-executing)
    """
    if x is None:
        return None
    if isinstance(x, (dict, list)):
        return x
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None

        # 1) strict JSON
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass

        # 2) cleaned JSON-ish
        s2 = _clean_json_like_text(s)
        if s2 and s2 != s:
            try:
                return json.loads(s2)
            except json.JSONDecodeError:
                pass

        # 3) Python literal
        try:
            return ast.literal_eval(s)
        except Exception:
            pass

        if s2 and s2 != s:
            try:
                return ast.literal_eval(s2)
            except Exception:
                pass

        return None
    return None


def build_module_code(parsed_functions: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for f in parsed_functions or []:
        c = f.get("code", "")
        if c and c.strip():
            parts.append(textwrap.dedent(c).rstrip())
    return ("\n\n".join(parts).strip() + "\n") if parts else ""


def extract_global_prefix(module_code: str) -> str:
    """
    Extract imports / globals / constants before the first decorator/def/class.
    Breaks on decorators too (prevents orphan decorator lines in prefix).
    """
    lines = module_code.splitlines()
    prefix: List[str] = []
    for line in lines:
        if re.match(r"^\s*@", line):
            break
        if re.match(r"^\s*(def|class)\s+\w+", line):
            break
        prefix.append(line)
    prefix_text = "\n".join(prefix).strip()
    return (prefix_text + "\n\n") if prefix_text else ""


def strip_top_level_execution(module_code: str) -> str:
    """
    Remove:
      - if __name__ == "__main__": blocks
      - bare calls to main() / __starting_point()
    """
    lines = module_code.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if re.match(r'^if\s+__name__\s*==\s*[\'"]__main__[\'"]\s*:\s*$', line):
            i += 1
            while i < len(lines) and (lines[i].startswith(" ") or lines[i].startswith("\t")):
                i += 1
            continue

        if re.match(r'^(main|__starting_point)\s*\(\s*\)\s*$', line):
            i += 1
            continue

        out.append(line)
        i += 1

    return ("\n".join(out).rstrip() + "\n") if out else ""


def skip_reason(func_name: str, func_code: str) -> Optional[str]:
    """Return a reason string if we should SKIP test generation for this function."""
    if not func_name:
        return "missing_name"
    if func_name in SKIP_FUNCTION_NAMES:
        return "entrypoint_or_ctor"
    if not func_code or not func_code.strip():
        return "empty"
    if _IO_GLUE_RE.search(func_code):
        return "io_glue"
    return None


def should_generate_tests(func_name: str, func_code: str) -> bool:
    return skip_reason(func_name, func_code) is None


def extract_first_def_name(code: str) -> Optional[str]:
    """
    Extract the first function name defined in a code snippet.
    Works for top-level defs and indented methods (e.g., inside class Solution).
    """
    if not code:
        return None
    m = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", code, flags=re.M)
    return m.group(1) if m else None


def extract_target_label(func_code: str, fallback_name: str) -> Tuple[str, str]:
    """
    Return (target_kind, human_label).
    """
    code = func_code or ""

    if re.search(r"^\s*class\s+Solution\b", code, flags=re.M):
        m = re.search(r"^\s+def\s+([A-Za-z_]\w*)\s*\(", code, flags=re.M)
        if m:
            method = m.group(1)
            return "solution_method", f"Solution().{method}(...)"
        return "class_or_unknown", "Solution.(method)"

    m = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", code, flags=re.M)
    if m:
        fn = m.group(1)
        return "function", f"{fn}(...)"

    return "class_or_unknown", fallback_name


def find_called_function_names(func_code: str, candidates: List[str]) -> List[str]:
    """
    Heuristic: extract called function names that are also step candidates.
    Used to include a small dependency slice.
    """
    if not func_code:
        return []

    cand = set(candidates)
    ignore = {
        "print", "input", "len", "range", "map", "min", "max", "sum", "sorted",
        "set", "list", "dict", "tuple", "int", "float", "str", "abs", "all", "any",
        "enumerate", "zip", "open"
    }

    names = re.findall(r"\b([A-Za-z_]\w*)\s*\(", func_code)
    out: List[str] = []
    for n in names:
        if n in ignore:
            continue
        if n in cand:
            out.append(n)

    seen = set()
    uniq: List[str] = []
    for n in out:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


def truncate_text_to_tokens(text: str, tokenizer, max_tokens: int) -> str:
    ids = tokenizer.encode(text)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens])


# =============================================================================
# JSON extraction / parsing
# =============================================================================

def _strip_json_comments(s: str) -> str:
    """Remove //... and #... comments outside of strings (best-effort)."""
    if not s:
        return ""
    out: List[str] = []
    in_str: Optional[str] = None
    escape = False
    i = 0
    while i < len(s):
        ch = s[i]
        if in_str is not None:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":  # backslash
                escape = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue

        # Not in a string
        if ch in ("'", '"'):
            in_str = ch
            out.append(ch)
            i += 1
            continue

        # Line comments
        if ch == "#":
            while i < len(s) and s[i] not in "\n\r":
                i += 1
            continue
        if ch == "/" and i + 1 < len(s) and s[i + 1] == "/":
            i += 2
            while i < len(s) and s[i] not in "\n\r":
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _remove_trailing_commas(s: str) -> str:
    """Remove trailing commas before ] or } (common LLM issue)."""
    if not s:
        return ""
    # Repeat until stable to handle nested structures
    prev = None
    cur = s
    for _ in range(3):
        prev = cur
        cur = re.sub(r",(\s*[}\]])", r"\1", cur)
        if cur == prev:
            break
    return cur


def _clean_json_like_text(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    s = _strip_json_comments(s)
    s = _remove_trailing_commas(s)
    return s.strip()


def _balanced_span(text: str, start: int, open_ch: str, close_ch: str) -> Optional[Tuple[int, int]]:
    """Return (start,end) of the first balanced {...} or [...] span starting at `start`."""
    depth = 0
    in_str: Optional[str] = None
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if in_str is not None:
            if escape:
                escape = False
            elif ch == "\\":  # backslash
                escape = True
            elif ch == in_str:
                in_str = None
            continue

        # Not in string
        if ch in ("'", '"'):
            in_str = ch
            continue

        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return (start, i + 1)

    return None


def extract_json_candidates(text: str, max_candidates: int = 12) -> List[str]:
    """
    Extract plausible JSON / JSON-like fragments from a model output.

    Tries (in order):
      - ```json ...``` blocks
      - ``` ... ``` blocks (generic)
      - balanced {...} / [...] spans found in the raw text

    Returns up to `max_candidates` unique fragments.
    """
    if not text:
        return []

    candidates: List[str] = []

    # 1) fenced blocks
    for m in re.finditer(r"```json\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
        frag = m.group(1).strip()
        if frag:
            candidates.append(frag)

    for m in re.finditer(r"```\s*(.*?)```", text, flags=re.DOTALL):
        frag = m.group(1).strip()
        if frag:
            candidates.append(frag)

    # 2) balanced spans (limit starts so this stays cheap)
    s = text.strip()
    starts: List[Tuple[int, str, str]] = []
    for open_char, op, cl in [("{", "{", "}"), ("[", "[", "]")]:
        idx = 0
        while idx < len(s) and len(starts) < 40:
            j = s.find(open_char, idx)
            if j == -1:
                break
            starts.append((j, op, cl))
            idx = j + 1

    starts.sort(key=lambda t: t[0])

    for j, op, cl in starts[: max_candidates * 2]:
        span = _balanced_span(s, j, op, cl)
        if span is None:
            continue
        frag = s[span[0] : span[1]].strip()
        if frag:
            candidates.append(frag)
        if len(candidates) >= max_candidates:
            break

    # De-duplicate preserving order
    seen = set()
    uniq: List[str] = []
    for c in candidates:
        key = c.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        uniq.append(key)

    return uniq[:max_candidates]


def extract_json_block(text: str) -> str:
    """
    Backwards-compatible helper: return the "best" single JSON fragment for logging/repair prompts.
    """
    cands = extract_json_candidates(text, max_candidates=8)
    if not cands:
        return ""
    # Prefer the first fragment that parses
    for c in cands:
        obj = safe_json_loads(_clean_json_like_text(c))
        if isinstance(obj, (dict, list)):
            return c
    return cands[0]


def _normalize_cases_obj(obj: Any) -> Optional[List[Any]]:
    """Accept {"cases":[...]} or other common keys, or a bare list."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("cases", "test_cases", "tests", "inputs", "input_cases", "data"):
            v = obj.get(k)
            if isinstance(v, list):
                return v
        return None
    return None


def parse_cases_from_llm(raw_text: str) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    """
    Returns (cases, message).

    cases is a list of dicts:
      {"name": str, "args": list, "kwargs": dict}
    """
    cands = extract_json_candidates(raw_text, max_candidates=10)
    if not cands:
        return None, "No JSON-like fragment found in model output."

    last_err = ""
    for frag in cands:
        frag2 = _clean_json_like_text(frag)
        obj = safe_json_loads(frag2) if frag2 else safe_json_loads(frag)
        cases_any = _normalize_cases_obj(obj)
        if cases_any is None:
            last_err = "Parsed JSON but did not find a 'cases' list."
            continue

        norm: List[Dict[str, Any]] = []
        for idx, c in enumerate(cases_any):
            name = f"case_{idx}"
            args: Any = []
            kwargs: Any = {}

            if isinstance(c, dict):
                name = str(c.get("name", name))

                if "args" in c:
                    args = c.get("args")
                elif "inputs" in c:
                    args = c.get("inputs")
                elif "input" in c and not isinstance(c.get("input"), dict):
                    args = c.get("input")
                else:
                    # Plain dict with no args/kwargs -> treat as kwargs (named params).
                    args = []
                    kwargs = {k: v for k, v in c.items() if k != "name"}
                    if "kwargs" in c:
                        kwargs = c.get("kwargs")

                if "kwargs" in c:
                    kwargs = c.get("kwargs", kwargs)

            elif isinstance(c, (list, tuple)):
                args = list(c)
                kwargs = {}
            else:
                # Scalar -> 1-arg call
                args = [c]
                kwargs = {}

            # Normalize args/kwargs types
            if args is None:
                args = []
            if isinstance(args, tuple):
                args = list(args)
            if not isinstance(args, list):
                args = [args]

            if kwargs is None:
                kwargs = {}
            if not isinstance(kwargs, dict):
                kwargs = {}

            norm.append({"name": name, "args": args, "kwargs": kwargs})

        # Filter out obviously bad items
        norm = [c for c in norm if isinstance(c.get("args"), list) and isinstance(c.get("kwargs"), dict)]
        if not norm:
            last_err = "No valid cases after normalization."
            continue

        return norm, "ok"

    return None, last_err or "Failed to parse JSON cases."


# =============================================================================
# Qwen chat prompt templates (JSON case generation)
# =============================================================================

_SYSTEM_PROMPT = (
   "You are an expert Python QA engineer who specializes in finding edge cases and boundary failures. "
    "You must output ONLY valid JSON, with no Markdown, no explanations, no extra keys."
)
_JSON_SCHEMA_HINT = (
    "Output must be a JSON object with this exact schema:\n"
    "{\n"
    '  "cases": [\n'
    '    {"name": "short_name", "args": [...], "kwargs": {...}},\n'
    "    ...\n"
    "  ]\n"
    "}\n"
    "Rules:\n"
    "- args must be a JSON array; kwargs must be a JSON object (use {} if none).\n"
    "- Use only JSON-serializable values: null, true/false, numbers, strings, lists, objects.\n"
    "- Keep inputs physically SMALL (e.g., arrays under 5 items, integers between -50 and 50) to avoid execution timeouts.\n"
    "- The test suite MUST include at least one or two ADVERSARIAL EDGE CASES (e.g., empty lists `[]`, empty strings `\"\"`, zero `0`, or negative numbers `-1`).\n"
    "- Do NOT make every case an edge case. Provide a balanced mix of typical and boundary inputs.\n"
    "- Do NOT include expected outputs.\n"
    "- Provide 4 to 6 diverse cases.\n"
)

def _apply_chat_template(tokenizer, system_msg: str, user_msg: str) -> str:
    """
    Use the tokenizer's chat template if available (recommended for Qwen).
    Fallback to a minimal <|im_start|> template.
    """
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except TypeError:
            # Some tokenizers use a different signature.
            return tokenizer.apply_chat_template(messages, tokenize=False)
    # Fallback (Qwen-style)
    return (
        "<|im_start|>system\n" + system_msg + "<|im_end|>\n"
        "<|im_start|>user\n" + user_msg + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def create_qwen_cases_prompt(
    tokenizer,
    problem_description: str,
    code_solution: str,
    target_label: str,
) -> str:
    user = (
        "You will be given a programming problem and a Python code solution.\n"
        f"Your job is to propose unit test INPUTS for the specific target step:\n"
        f"{target_label}\n\n"
        "IMPORTANT: We will compute expected outputs by executing the given code solution.\n"
        "So you ONLY provide inputs (args/kwargs).\n\n"
        + _JSON_SCHEMA_HINT
        + "\n"
        "### problem\n"
        f"{problem_description.strip()}\n\n"
        "### code_solution\n"
        f"{code_solution.rstrip()}\n"
    )
    return _apply_chat_template(tokenizer, _SYSTEM_PROMPT, user)


def create_qwen_cases_repair_prompt(
    tokenizer,
    problem_description: str,
    code_solution: str,
    target_label: str,
    previous_json: str,
    failure_message: str,
) -> str:
    user = (
        "A previous attempt to propose JSON test cases FAILED.\n"
        f"Target step: {target_label}\n\n"
        "Fix the JSON test cases so that:\n"
        "- The JSON is valid and follows the schema.\n"
        "- Cases are small and runnable.\n"
        "- Cases actually call the target step.\n\n"
        + _JSON_SCHEMA_HINT
        + "\n"
        "### problem\n"
        f"{problem_description.strip()}\n\n"
        "### code_solution\n"
        f"{code_solution.rstrip()}\n\n"
        "### previous_json\n"
        f"{previous_json.strip()}\n\n"
        "### failure\n"
        f"{failure_message.strip()}\n"
    )
    return _apply_chat_template(tokenizer, _SYSTEM_PROMPT, user)


# =============================================================================
# Context building with token budget
# =============================================================================

def _make_context_candidates(
    parsed_functions: List[Dict[str, Any]],
    target_code: str,
    full_module_code: str,
    target_block_name: str = "",
) -> List[Tuple[str, str]]:
    """
    Build progressively larger code contexts.
    Prefer smaller contexts first to encourage step-focused cases.
    """
    safe_full = full_module_code  # already stripped at load time

    name_to_code = {f.get("name", ""): (f.get("code", "") or "") for f in parsed_functions or []}
    all_names = [n for n in name_to_code.keys() if n]

    target_def_name = extract_first_def_name(target_code) or ""
    exclude_names = {n for n in [target_block_name, target_def_name] if n}

    context_names = [
        n for n in all_names
        if n not in {"main", "__starting_point"} and n not in exclude_names
    ]

    prefix = extract_global_prefix(safe_full)
    deps = find_called_function_names(target_code, context_names)

    dep_blocks: List[str] = []
    for dep in deps:
        c = name_to_code.get(dep, "")
        if c and c.strip():
            dep_blocks.append(textwrap.dedent(c).rstrip())

    reduced = (prefix + "\n\n".join([*dep_blocks, textwrap.dedent(target_code).rstrip()])).strip() + "\n"
    reduced2 = (prefix + textwrap.dedent(target_code).rstrip()).strip() + "\n"

    return [
        ("deps+target", reduced),
        ("target_only", reduced2),
        ("full", safe_full),
    ]


def build_prompt_with_token_budget(
    problem_description: str,
    parsed_functions: List[Dict[str, Any]],
    target_func: Dict[str, Any],
    full_module_code: str,
    tokenizer,
    token_limit: int,
) -> Tuple[str, Dict[str, Any]]:
    target_code = target_func.get("code", "") or ""
    target_kind, target_label = extract_target_label(target_code, target_func.get("name", "target"))

    contexts = _make_context_candidates(
        parsed_functions=parsed_functions,
        target_code=target_code,
        full_module_code=full_module_code,
        target_block_name=target_func.get("name", "") or "",
    )

    for mode, code_ctx in contexts:
        prompt = create_qwen_cases_prompt(tokenizer, problem_description, code_ctx, target_label)
        ptoks = len(tokenizer.encode(prompt))
        if ptoks <= token_limit:
            return prompt, {
                "target_kind": target_kind,
                "target_label": target_label,
                "context_mode": mode,
                "prompt_tokens": ptoks,
            }

        # Try truncating question
        q_ids = tokenizer.encode(problem_description.strip())
        overhead = ptoks - len(q_ids)
        allowed_q = max(64, token_limit - overhead)
        trunc_q = truncate_text_to_tokens(problem_description.strip(), tokenizer, allowed_q)
        prompt2 = create_qwen_cases_prompt(tokenizer, trunc_q, code_ctx, target_label)
        ptoks2 = len(tokenizer.encode(prompt2))
        if ptoks2 <= token_limit:
            return prompt2, {
                "target_kind": target_kind,
                "target_label": target_label,
                "context_mode": mode + "+truncQ",
                "prompt_tokens": ptoks2,
                "question_truncated": True,
            }

    # Hard fallback
    trunc_q = truncate_text_to_tokens(problem_description.strip(), tokenizer, 256)
    code_ctx = truncate_text_to_tokens(full_module_code, tokenizer, max(256, token_limit // 2))
    prompt = create_qwen_cases_prompt(tokenizer, trunc_q, code_ctx, target_label)
    return prompt, {
        "target_kind": target_kind,
        "target_label": target_label,
        "context_mode": "fallback_truncated",
        "prompt_tokens": len(tokenizer.encode(prompt)),
        "question_truncated": True,
        "code_truncated": True,
    }


def build_repair_prompt_with_token_budget(
    problem_description: str,
    parsed_functions: List[Dict[str, Any]],
    target_func: Dict[str, Any],
    full_module_code: str,
    previous_json: str,
    failure_message: str,
    tokenizer,
    token_limit: int,
) -> Tuple[str, Dict[str, Any]]:
    target_code = target_func.get("code", "") or ""
    target_kind, target_label = extract_target_label(target_code, target_func.get("name", "target"))

    contexts = _make_context_candidates(
        parsed_functions=parsed_functions,
        target_code=target_code,
        full_module_code=full_module_code,
        target_block_name=target_func.get("name", "") or "",
    )

    prev0 = previous_json.strip()
    fail0 = failure_message.strip()

    slice_plans = [(256, 256), (128, 128), (64, 64)]

    for mode, code_ctx in contexts:
        for prev_tok, fail_tok in slice_plans:
            prev = truncate_text_to_tokens(prev0, tokenizer, prev_tok) if prev0 else ""
            fail = truncate_text_to_tokens(fail0, tokenizer, fail_tok) if fail0 else ""

            prompt = create_qwen_cases_repair_prompt(
                tokenizer, problem_description, code_ctx, target_label, prev, fail
            )
            ptoks = len(tokenizer.encode(prompt))
            if ptoks <= token_limit:
                return prompt, {
                    "target_kind": target_kind,
                    "target_label": target_label,
                    "context_mode": f"{mode}|prev{prev_tok}|fail{fail_tok}",
                    "prompt_tokens": ptoks,
                }

            # Truncate question too
            q_ids = tokenizer.encode(problem_description.strip())
            overhead = ptoks - len(q_ids)
            allowed_q = max(64, token_limit - overhead)
            trunc_q = truncate_text_to_tokens(problem_description.strip(), tokenizer, allowed_q)
            prompt2 = create_qwen_cases_repair_prompt(
                tokenizer, trunc_q, code_ctx, target_label, prev, fail
            )
            ptoks2 = len(tokenizer.encode(prompt2))
            if ptoks2 <= token_limit:
                return prompt2, {
                    "target_kind": target_kind,
                    "target_label": target_label,
                    "context_mode": f"{mode}+truncQ|prev{prev_tok}|fail{fail_tok}",
                    "prompt_tokens": ptoks2,
                    "question_truncated": True,
                }

    # Fallback
    trunc_q = truncate_text_to_tokens(problem_description.strip(), tokenizer, 256)
    code_ctx = truncate_text_to_tokens(full_module_code, tokenizer, max(256, token_limit // 2))
    prev = truncate_text_to_tokens(prev0, tokenizer, 64) if prev0 else ""
    fail = truncate_text_to_tokens(fail0, tokenizer, 64) if fail0 else ""
    prompt = create_qwen_cases_repair_prompt(tokenizer, trunc_q, code_ctx, target_label, prev, fail)
    return prompt, {
        "target_kind": target_kind,
        "target_label": target_label,
        "context_mode": "fallback_repair_truncated",
        "prompt_tokens": len(tokenizer.encode(prompt)),
        "question_truncated": True,
        "code_truncated": True,
        "prev_truncated": True,
        "fail_truncated": True,
    }


# =============================================================================
# Execution workers
# =============================================================================

def _build_and_run_tests_from_cases_worker(
    module_code: str,
    cases: List[Dict[str, Any]],
    target_def_name: str,
    target_kind: str,
    max_cases: int,
    q: mp.Queue,
) -> None:
    """
    Subprocess worker:
      1) exec(module_code)
      2) resolve the target callable and its code object
      3) run the target on proposed inputs to compute expected outputs
      4) build deterministic unittest code
      5) exec tests and run unittest with tracing to ensure target called
    """
    import types
    import unittest
    import sys
    import io as _io
    import copy as _copy
    import traceback as tb

    def _is_safe_obj(o: Any, depth: int = 0) -> bool:
        # Avoid huge / unrepr-able objects. Keep it conservative.
        if depth > 6:
            return False
        if o is None or isinstance(o, (bool, int, str)):
            return True
        if isinstance(o, float):
            # Avoid NaN/inf literals in generated code for now.
            return o == o and o not in (float("inf"), float("-inf"))
        if isinstance(o, (list, tuple)):
            return all(_is_safe_obj(x, depth + 1) for x in o)
        if isinstance(o, dict):
            return all(isinstance(k, (str, int, float, bool)) and _is_safe_obj(v, depth + 1) for k, v in o.items())
        if isinstance(o, set):
            return all(_is_safe_obj(x, depth + 1) for x in o)
        return False

    def _repr(o: Any) -> str:
        # Safe repr for built-ins. (We already filtered NaN/inf.)
        return repr(o)

    try:
        mod = types.ModuleType("candidate")
        mod.__dict__["__name__"] = "candidate"

        exec(module_code, mod.__dict__)

        # Resolve target callable + code object
        target_code_obj = None
        call_expr = None

        if target_kind == "solution_method":
            Sol = mod.__dict__.get("Solution")
            if Sol is None or not hasattr(Sol, target_def_name):
                q.put({"ok": False, "ntests": 0, "called": False, "error": "Target Solution method not found."})
                return
            unbound = getattr(Sol, target_def_name)
            if not callable(unbound) or not hasattr(unbound, "__code__"):
                q.put({"ok": False, "ntests": 0, "called": False, "error": "Target Solution method not callable."})
                return
            target_code_obj = unbound.__code__
            call_expr = f"Solution().{target_def_name}"
        else:
            fn = mod.__dict__.get(target_def_name)
            if fn is None or not callable(fn) or not hasattr(fn, "__code__"):
                q.put({"ok": False, "ntests": 0, "called": False, "error": "Target function not found/callable."})
                return
            target_code_obj = fn.__code__
            call_expr = target_def_name

        # Compute expected outputs from the known-good code
        computed: List[Dict[str, Any]] = []
        for c in cases[: max(1, max_cases * 2)]:  # allow some failures, then cap
            try:
                args0 = c.get("args", [])
                kwargs0 = c.get("kwargs", {})
                if not isinstance(args0, list) or not isinstance(kwargs0, dict):
                    continue

                # Ensure args/kwargs only contain safe JSON-ish objects (after parsing).
                if not _is_safe_obj(args0) or not _is_safe_obj(kwargs0):
                    continue

                args_run = _copy.deepcopy(args0)
                kwargs_run = _copy.deepcopy(kwargs0)

                if target_kind == "solution_method":
                    inst = mod.__dict__["Solution"]()
                    ret = getattr(inst, target_def_name)(*args_run, **kwargs_run)
                else:
                    ret = mod.__dict__[target_def_name](*args_run, **kwargs_run)

                # If return value is unsafe to embed, skip case.
                if not _is_safe_obj(ret):
                    continue

                # Capture post-state diffs only if something changed AND return is None.
                args_post = None
                kwargs_post = None
                if ret is None:
                    if args_run != args0:
                        args_post = args_run
                    if kwargs_run != kwargs0:
                        kwargs_post = kwargs_run

                computed.append({
                    "name": c.get("name", f"case_{len(computed)}"),
                    "args": args0,
                    "kwargs": kwargs0,
                    "expected": ret,
                    "args_post": args_post,
                    "kwargs_post": kwargs_post,
                })
                if len(computed) >= max_cases:
                    break
            except Exception:
                # Skip bad cases (exceptions on GT)
                continue

        if not computed:
            q.put({
                "ok": False,
                "ntests": 0,
                "called": False,
                "error": "All proposed cases failed or were unsafe; no usable cases.",
            })
            return

        # Build deterministic unittest code
        test_lines: List[str] = []
        test_lines.append("import unittest")
        test_lines.append("import copy")
        test_lines.append("")
        test_lines.append("class TestStep(unittest.TestCase):")
        test_lines.append("    \"\"\"Auto-generated tests for a single decomposed step.\"\"\"")
        test_lines.append("")
        test_lines.append("    def _call(self, args, kwargs):")
        test_lines.append(f"        return {call_expr}(*args, **kwargs)")
        test_lines.append("")

        for idx, tc in enumerate(computed):
            # sanitize method name
            base = re.sub(r"[^0-9A-Za-z_]+", "_", str(tc.get("name", f"case_{idx}"))).strip("_")
            if not base:
                base = f"case_{idx}"
            if re.match(r"^\d", base):
                base = "c_" + base
            method = f"test_{idx:02d}_{base}"

            args_repr = _repr(tc["args"])
            kwargs_repr = _repr(tc["kwargs"])
            exp_repr = _repr(tc["expected"])

            test_lines.append(f"    def {method}(self):")
            test_lines.append("        # Inputs proposed by LLM (expected derived from ground-truth code).")
            test_lines.append(f"        args = copy.deepcopy({args_repr})")
            test_lines.append(f"        kwargs = copy.deepcopy({kwargs_repr})")
            test_lines.append("        out = self._call(args, kwargs)")
            test_lines.append(f"        self.assertEqual(out, {exp_repr})")

            # Only enforce mutation if return is None and we observed changes on GT.
            if tc["expected"] is None and (tc["args_post"] is not None or tc["kwargs_post"] is not None):
                if tc["args_post"] is not None:
                    test_lines.append("        # Return is None; verify in-place mutation effects on args.")
                    test_lines.append(f"        self.assertEqual(args, {_repr(tc['args_post'])})")
                if tc["kwargs_post"] is not None:
                    test_lines.append("        # Return is None; verify in-place mutation effects on kwargs.")
                    test_lines.append(f"        self.assertEqual(kwargs, {_repr(tc['kwargs_post'])})")

            test_lines.append("")

        tests_code = "\n".join(test_lines).rstrip() + "\n"

        # Exec tests code into module namespace
        exec(tests_code, mod.__dict__)

        suite = unittest.defaultTestLoader.loadTestsFromModule(mod)
        ntests = suite.countTestCases()
        if ntests <= 0:
            q.put({
                "ok": False,
                "ntests": 0,
                "called": False,
                "error": "No unittest tests discovered after generation.",
            })
            return

        # Trace target calls (performance fix: tracer returns None)
        target_called = False
        called_names: set = set()

        def tracer(frame, event, arg):
            nonlocal target_called
            if event == "call":
                called_names.add(frame.f_code.co_name)
                if target_code_obj is not None and frame.f_code is target_code_obj:
                    target_called = True
            return None  # CRITICAL: no line tracing

        stream = _io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=0)

        sys.settrace(tracer)
        try:
            result = runner.run(suite)
        finally:
            sys.settrace(None)

        ok = bool(result.wasSuccessful())

        q.put({
            "ok": ok,
            "ntests": ntests,
            "called": target_called,
            "called_functions": sorted(called_names),
            "tests_code": tests_code,
            "output": stream.getvalue(),
            "num_cases_used": len(computed),
        })

    except Exception:
        try:
            sys.settrace(None)
        except Exception:
            pass
        q.put({
            "ok": False,
            "ntests": 0,
            "called": False,
            "error": tb.format_exc(),
        })


def _run_build_and_run_subprocess(
    module_code: str,
    cases: List[Dict[str, Any]],
    target_def_name: str,
    target_kind: str,
    max_cases: int,
    timeout_s: int,
) -> Dict[str, Any]:
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(
        target=_build_and_run_tests_from_cases_worker,
        args=(module_code, cases, target_def_name, target_kind, max_cases, q),
    )
    p.start()
    p.join(timeout=timeout_s)

    if p.is_alive():
        p.kill()
        return {"ok": False, "ntests": 0, "called": False, "error": f"timeout after {timeout_s}s"}

    if q.empty():
        return {"ok": False, "ntests": 0, "called": False, "error": "no result from subprocess"}

    return q.get()


# =============================================================================
# Validation (positive samples)
# =============================================================================

def validate_cases_on_solution(
    module_code: str,
    cases: List[Dict[str, Any]],
    target_kind: str,
    target_func_code: str,
    timeout_s: int,
    max_cases: int,
) -> Tuple[bool, str, int, str]:
    """
    Accept only if:
      - We can build a test suite from cases using the known-good code,
      - The tests pass on that known-good code,
      - And the target function is actually called during test execution.

    Returns: (accepted, message, ntests, tests_code_or_empty)
    """
    target_def_name = extract_first_def_name(target_func_code) or ""
    if not target_def_name:
        return False, "Rejected: could not extract target def name.", 0, ""

    res = _run_build_and_run_subprocess(
        module_code=module_code,
        cases=cases,
        target_def_name=target_def_name,
        target_kind=target_kind,
        max_cases=max_cases,
        timeout_s=timeout_s,
    )

    ntests = int(res.get("ntests", 0))

    err = res.get("error", "")
    if "timeout" in err:
        return False, f"Rejected: execution timeout after {timeout_s}s.", ntests, ""

    if not res.get("ok", False):
        msg = res.get("output") or err or "Unknown failure"
        return False, f"Rejected: tests failed.\n{msg}", ntests, ""

    if not res.get("called", True):
        called = res.get("called_functions", [])
        return False, (
            f"Rejected: tests passed but never called '{target_def_name}'. "
            f"Functions called (first 10): {called[:10]}"
        ), ntests, ""

    tests_code = res.get("tests_code", "") or ""
    if not tests_code.strip():
        return False, "Rejected: internal error (empty tests_code).", ntests, ""

    return True, "Accepted: tests pass and execute the target function.", ntests, tests_code


# =============================================================================
# Loading passed samples
# =============================================================================

def load_passed_samples(
    decomposed_file: str,
    eval_results_file: str,
    dataset_path: str = "data/taco/train",
) -> List[Dict[str, Any]]:
    print(f"Loading dataset: {dataset_path}")
    dataset = load_from_disk(dataset_path)

    print(f"  Loaded {len(dataset)} samples")

    print(f"Loading decomposed solutions: {decomposed_file}")
    with open(decomposed_file, "r") as f:
        decomposed_data = json.load(f)

    decomposed_by_id: Dict[int, Dict[str, Any]] = {}
    for sample in decomposed_data.get("results", []):
        tid = sample.get("dataset_index")
        if tid is not None:
            decomposed_by_id[int(tid)] = sample

    print(f"  Loaded {len(decomposed_by_id)} decomposed samples")

    print(f"Loading eval results: {eval_results_file}")
    with open(eval_results_file, "r") as f:
        eval_data = json.load(f)

    eval_results = eval_data.get("results", {})

    passed_samples: List[Dict[str, Any]] = []

    for task_id_str, result in eval_results.items():
        task_id = int(task_id_str)

        passed = False
        if isinstance(result, dict):
            passed = bool(result.get("passed", False))
        else:
            try:
                passed = any(all(x is True or x == 1 for x in gen_res) for gen_res in result)
            except Exception:
                passed = False

        if not passed:
            continue

        sample = decomposed_by_id.get(task_id)
        if not sample:
            continue

        parsed_functions = sample.get("parsed_functions", []) or []

        # Build + strip module code ONCE here (known-good)
        module_code = build_module_code(parsed_functions)
        module_code = strip_top_level_execution(module_code)
        if not module_code.strip():
            continue

        testable = [
            f for f in parsed_functions
            if should_generate_tests(f.get("name", ""), f.get("code", ""))
        ]
        if not testable:
            continue

        sample = dict(sample)
        sample["task_id"] = task_id
        sample["testable_functions"] = testable
        sample["module_code"] = module_code  # pre-stripped

        # Recover the original problem statement.
        try:
            dataset_sample = dataset[task_id]
            sample["question"] = dataset_sample.get("question", "") or ""
        except Exception:
            sample["question"] = ""

        passed_samples.append(sample)

    print(f"  Found {len(passed_samples)} passed samples with testable functions")
    return passed_samples


# =============================================================================
# Checkpointing
# =============================================================================

def load_checkpoint(checkpoint_path: Path) -> Dict[str, Any]:
    if checkpoint_path.exists():
        with open(checkpoint_path, "r") as f:
            return json.load(f)
    return {"processed_task_ids": [], "results": [], "last_updated": None, "config": None}


def save_checkpoint(
    checkpoint_path: Path,
    processed_task_ids: List[int],
    results: List[Dict[str, Any]],
    config: GenerationConfig,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "w") as f:
        json.dump(
            {
                "processed_task_ids": sorted(processed_task_ids),
                "results": results,
                "last_updated": datetime.now().isoformat(),
                "config": asdict(config),
            },
            f,
            indent=2,
        )


# =============================================================================
# Generation loop
# =============================================================================

def generate_unit_tests(
    samples: List[Dict[str, Any]],
    config: GenerationConfig,
    output_dir: Path,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    from vllm import LLM, SamplingParams

    checkpoint_path = output_dir / "checkpoint_unit_tests.json"

    if resume:
        ckpt = load_checkpoint(checkpoint_path)
        processed_ids = set(ckpt.get("processed_task_ids", []))
        results = ckpt.get("results", [])
        print(f"Resuming: {len(processed_ids)} tasks already processed")
    else:
        processed_ids = set()
        results = []

    samples_to_process = [s for s in samples if int(s["task_id"]) not in processed_ids]
    if not samples_to_process:
        print("All samples already processed!")
        return results

    print(f"Processing {len(samples_to_process)} tasks...")

    print(f"\nInitializing model: {config.model_name}")
    llm_kwargs = dict(
        model=config.model_name,
        trust_remote_code=True,
        seed=config.seed,
        tensor_parallel_size=config.tensor_parallel_size,
        max_model_len=config.max_model_len,
        gpu_memory_utilization=config.gpu_memory_utilization,
    )
    if config.dtype:
        llm_kwargs["dtype"] = config.dtype

    llm = LLM(**llm_kwargs)

    tokenizer = llm.get_tokenizer()

    safe_prompt_limit = config.max_model_len - config.max_tokens - config.prompt_margin
    if safe_prompt_limit < 512:
        raise ValueError(
            f"Prompt budget too small: {safe_prompt_limit}. "
            f"Increase max_model_len or decrease max_tokens/prompt_margin."
        )

    sampling_params = SamplingParams(
        temperature=config.temperature,
        top_p=config.top_p,
        max_tokens=config.max_tokens,
    )

    num_batches = (len(samples_to_process) + config.batch_size - 1) // config.batch_size

    for batch_idx in tqdm(range(num_batches), desc="Generating JSON test cases"):
        batch_start = batch_idx * config.batch_size
        batch_end = min(batch_start + config.batch_size, len(samples_to_process))
        batch_samples = samples_to_process[batch_start:batch_end]

        # ---------------------------------------------------------
        # Build prompts (one per testable function)
        # ---------------------------------------------------------
        all_prompts: List[str] = []
        prompt_meta: List[Dict[str, Any]] = []

        for sample in batch_samples:
            parsed_functions = sample.get("parsed_functions", []) or []
            testable_functions = sample.get("testable_functions", []) or []
            module_code = sample.get("module_code", "") or ""
            question = sample.get("question", "") or ""

            for func in testable_functions:
                prompt, meta = build_prompt_with_token_budget(
                    problem_description=question,
                    parsed_functions=parsed_functions,
                    target_func=func,
                    full_module_code=module_code,
                    tokenizer=tokenizer,
                    token_limit=safe_prompt_limit,
                )
                all_prompts.append(prompt)
                prompt_meta.append(
                    {
                        "task_id": int(sample["task_id"]),
                        "func_name": func.get("name", ""),
                        "func_code": func.get("code", "") or "",
                        "target_kind": meta.get("target_kind", "function"),
                        "target_label": meta.get("target_label", ""),
                        "context_mode": meta.get("context_mode", ""),
                        "prompt_tokens": meta.get("prompt_tokens", None),
                    }
                )

        if not all_prompts:
            continue

        outputs = llm.generate(all_prompts, sampling_params)

        # Group generations by task_id
        task_generated: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for meta, out in zip(prompt_meta, outputs):
            raw = out.outputs[0].text if out.outputs else ""
            cases, parse_msg = parse_cases_from_llm(raw)
            task_generated[meta["task_id"]].append(
                {
                    "func_name": meta["func_name"],
                    "func_code": meta["func_code"],
                    "target_kind": meta["target_kind"],
                    "target_label": meta["target_label"],
                    "context_mode": meta["context_mode"],
                    "prompt_tokens": meta["prompt_tokens"],
                    "raw_generation": raw,
                    "cases": cases,  # None if parse failed
                    "parse_msg": parse_msg,
                }
            )

        # ---------------------------------------------------------
        # First validation pass
        # ---------------------------------------------------------
        rejected_jobs: List[Dict[str, Any]] = []

        for sample in batch_samples:
            task_id = int(sample["task_id"])
            module_code = sample.get("module_code", "") or ""  # pre-stripped
            question = sample.get("question", "") or ""
            parsed_functions = sample.get("parsed_functions", []) or []

            gen_list = task_generated.get(task_id, [])
            gen_by_name = {g["func_name"]: g for g in gen_list if g.get("func_name")}

            for pf in parsed_functions:
                name = pf.get("name", "")
                code = pf.get("code", "") or ""

                # Skip non-testable functions
                reason = skip_reason(name, code)
                if reason:
                    pf["has_valid_test"] = False
                    pf["unit_tests_status"] = "skipped"
                    pf["skip_reason"] = reason
                    pf["generated_unit_tests"] = []
                    pf["step_label"] = None
                    continue

                if name not in gen_by_name:
                    pf["has_valid_test"] = False
                    pf["unit_tests_status"] = "missing_generation"
                    pf["generated_unit_tests"] = []
                    pf["step_label"] = None
                    continue

                g = gen_by_name[name]

                pf["unit_tests_attempts"] = 1
                pf["unit_test_prompt_context_mode_first"] = g.get("context_mode")
                pf["unit_test_prompt_tokens_first"] = g.get("prompt_tokens")
                pf["unit_test_raw_first"] = g.get("raw_generation")
                pf["unit_test_parse_msg_first"] = g.get("parse_msg")

                if not g.get("cases"):
                    msg = f"Rejected: could not parse cases. {g.get('parse_msg')}"
                    pf["generated_unit_tests"] = []
                    pf["unit_tests_status"] = "rejected"
                    pf["unit_tests_validation_msg_first"] = msg
                    pf["unit_tests_num_cases_first"] = 0
                    pf["has_valid_test"] = False
                    pf["step_label"] = None

                    rejected_jobs.append(
                        {
                            "task_id": task_id,
                            "question": question,
                            "module_code": module_code,
                            "parsed_functions": parsed_functions,
                            "pf_ref": pf,
                            "target_func": {"name": name, "code": g["func_code"]},
                            "target_kind": g["target_kind"],
                            "prev_json": extract_json_block(g.get("raw_generation", "")) or g.get("raw_generation", ""),
                            "failure_msg": msg,
                        }
                    )
                    continue

                ok, msg, ntests, tests_code = validate_cases_on_solution(
                    module_code=module_code,
                    cases=g["cases"],
                    target_kind=g["target_kind"],
                    target_func_code=g["func_code"],
                    timeout_s=config.exec_timeout,
                    max_cases=config.max_cases_per_step,
                )

                pf["unit_tests_validation_msg_first"] = msg
                pf["unit_tests_num_cases_first"] = ntests

                if ok:
                    pf["generated_unit_tests"] = tests_code.splitlines()
                    pf["unit_tests_status"] = "accepted"
                    pf["unit_tests_validation_msg"] = msg
                    pf["unit_tests_num_cases"] = ntests
                    pf["has_valid_test"] = True
                    pf["step_label"] = 1  # positive sample
                else:
                    pf["generated_unit_tests"] = []
                    pf["unit_tests_status"] = "rejected"
                    pf["unit_tests_validation_msg"] = msg
                    pf["unit_tests_num_cases"] = ntests
                    pf["has_valid_test"] = False
                    pf["step_label"] = None

                    rejected_jobs.append(
                        {
                            "task_id": task_id,
                            "question": question,
                            "module_code": module_code,
                            "parsed_functions": parsed_functions,
                            "pf_ref": pf,
                            "target_func": {"name": name, "code": g["func_code"]},
                            "target_kind": g["target_kind"],
                            "prev_json": extract_json_block(g.get("raw_generation", "")) or g.get("raw_generation", ""),
                            "failure_msg": msg,
                        }
                    )

        # ---------------------------------------------------------
        # Retry pass (once per rejected function)
        # ---------------------------------------------------------
        if rejected_jobs:
            repair_prompts: List[str] = []
            repair_meta: List[Dict[str, Any]] = []

            for job in rejected_jobs:
                prompt, meta = build_repair_prompt_with_token_budget(
                    problem_description=job["question"],
                    parsed_functions=job["parsed_functions"],
                    target_func=job["target_func"],
                    full_module_code=job["module_code"],
                    previous_json=job["prev_json"],
                    failure_message=job["failure_msg"],
                    tokenizer=tokenizer,
                    token_limit=safe_prompt_limit,
                )
                repair_prompts.append(prompt)
                repair_meta.append(
                    {
                        "job": job,
                        "context_mode": meta.get("context_mode", ""),
                        "prompt_tokens": meta.get("prompt_tokens", None),
                    }
                )

            rep_outs = llm.generate(repair_prompts, sampling_params)

            for meta, out in zip(repair_meta, rep_outs):
                job = meta["job"]
                pf = job["pf_ref"]

                raw = out.outputs[0].text if out.outputs else ""
                cases, parse_msg = parse_cases_from_llm(raw)

                pf["unit_tests_attempts"] = 2
                pf["unit_test_prompt_context_mode_retry"] = meta.get("context_mode")
                pf["unit_test_prompt_tokens_retry"] = meta.get("prompt_tokens")
                pf["unit_test_raw_retry"] = raw
                pf["unit_test_parse_msg_retry"] = parse_msg

                if not cases:
                    msg = f"Rejected: could not parse cases. {parse_msg}"
                    pf["generated_unit_tests"] = []
                    pf["unit_tests_status"] = "missing"
                    pf["unit_tests_validation_msg"] = msg
                    pf["unit_tests_num_cases"] = 0
                    pf["has_valid_test"] = False
                    pf["step_label"] = None
                    continue

                ok, msg, ntests, tests_code = validate_cases_on_solution(
                    module_code=job["module_code"],
                    cases=cases,
                    target_kind=job["target_kind"],
                    target_func_code=job["target_func"]["code"],
                    timeout_s=config.exec_timeout,
                    max_cases=config.max_cases_per_step,
                )

                if ok:
                    pf["generated_unit_tests"] = tests_code.splitlines()
                    pf["unit_tests_status"] = "accepted"
                    pf["unit_tests_validation_msg"] = msg
                    pf["unit_tests_num_cases"] = ntests
                    pf["has_valid_test"] = True
                    pf["step_label"] = 1
                else:
                    pf["generated_unit_tests"] = []
                    pf["unit_tests_status"] = "missing"
                    pf["unit_tests_validation_msg"] = msg
                    pf["unit_tests_num_cases"] = ntests
                    pf["has_valid_test"] = False
                    pf["step_label"] = None

        # ---------------------------------------------------------
        # Finalize batch entries
        # ---------------------------------------------------------
        for sample in batch_samples:
            task_id = int(sample["task_id"])
            parsed_functions = sample.get("parsed_functions", []) or []

            accepted = sum(1 for pf in parsed_functions if pf.get("unit_tests_status") == "accepted")
            rejected = sum(1 for pf in parsed_functions if pf.get("unit_tests_status") in ("rejected", "missing"))
            skipped = sum(1 for pf in parsed_functions if pf.get("unit_tests_status") in ("skipped", "missing_generation"))
            covered = sum(1 for pf in parsed_functions if pf.get("has_valid_test", False))
            total = len(parsed_functions)
            coverage = covered / total if total > 0 else 0.0

            skip_counts: Counter = Counter()
            for pf in parsed_functions:
                r = skip_reason(pf.get("name", ""), pf.get("code", "") or "")
                if r:
                    skip_counts[r] += 1

            results.append(
                {
                    "task_id": task_id,
                    "dataset_index": sample.get("dataset_index"),
                    "difficulty": sample.get("difficulty"),
                    "num_functions": total,
                    "num_testable_functions": len(sample.get("testable_functions", [])),
                    "accepted_tests_functions": accepted,
                    "rejected_tests_functions": rejected,
                    "skipped_functions": skipped,
                    "covered_functions": covered,
                    "coverage_ratio": coverage,
                    "skip_reason_counts": dict(skip_counts),
                    "parsed_functions": parsed_functions,
                }
            )
            processed_ids.add(task_id)

        if (batch_idx + 1) % max(1, config.checkpoint_every) == 0:
            save_checkpoint(checkpoint_path, list(processed_ids), results, config)
            print(f"[Checkpoint] Saved at batch {batch_idx + 1} -> {checkpoint_path}")

    save_checkpoint(checkpoint_path, list(processed_ids), results, config)
    return results


# =============================================================================
# Results saving
# =============================================================================

def save_results(results: List[Dict[str, Any]], output_file: Path) -> Path:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(results)} tasks to {output_file}")
    return output_file


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate unit tests for decomposed functions (JSON cases + Qwen).")
    parser.add_argument("--decomposed-file", type=str, required=True)
    parser.add_argument("--eval-results", type=str, required=True)
    parser.add_argument("--dataset-path", type=str, default="data/taco/train", help="Path to the saved TACO/APPS dataset")
    parser.add_argument("--output-file", type=str, default="artifacts/unit_tests.jsonl")

    parser.add_argument("--model", type=str, default=GenerationConfig.model_name)
    parser.add_argument("--dtype", type=str, default=GenerationConfig.dtype)
    parser.add_argument("--tensor-parallel-size", type=int, default=GenerationConfig.tensor_parallel_size)
    parser.add_argument("--gpu-memory-utilization", type=float, default=GenerationConfig.gpu_memory_utilization)

    parser.add_argument("--temperature", type=float, default=GenerationConfig.temperature)
    parser.add_argument("--top-p", type=float, default=GenerationConfig.top_p)
    parser.add_argument("--max-tokens", type=int, default=GenerationConfig.max_tokens)
    parser.add_argument("--batch-size", type=int, default=GenerationConfig.batch_size)
    parser.add_argument("--seed", type=int, default=GenerationConfig.seed)

    parser.add_argument("--max-model-len", type=int, default=GenerationConfig.max_model_len)
    parser.add_argument("--prompt-margin", type=int, default=GenerationConfig.prompt_margin)
    parser.add_argument("--exec-timeout", type=int, default=GenerationConfig.exec_timeout)
    parser.add_argument("--max-cases-per-step", type=int, default=GenerationConfig.max_cases_per_step)

    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=GenerationConfig.checkpoint_every)

    args = parser.parse_args()

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    config = GenerationConfig(
        model_name=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        max_model_len=args.max_model_len,
        prompt_margin=args.prompt_margin,
        exec_timeout=args.exec_timeout,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        max_cases_per_step=args.max_cases_per_step,
    )

    output_file = Path(args.output_file)
    output_dir = output_file.parent

    print("=" * 70)
    print("Unit Test Generation (JSON cases) with Qwen (vLLM)")
    print("=" * 70)
    print(f"Model:                  {config.model_name}")
    print(f"Dtype:                  {config.dtype}")
    print(f"Tensor parallel size:   {config.tensor_parallel_size}")
    print(f"GPU mem utilization:    {config.gpu_memory_utilization}")
    print(f"Decomposed file:        {args.decomposed_file}")
    print(f"Eval results:           {args.eval_results}")
    print(f"Dataset path:           {args.dataset_path}")
    print(f"Output file:            {output_file}")
    print(f"Max cases per step:     {config.max_cases_per_step}")
    print(f"Prompt budget:          {config.max_model_len - config.max_tokens - config.prompt_margin} tokens")
    print(f"Exec timeout per step:  {config.exec_timeout}s")
    print("Retry once per step:    True")
    print()

    samples = load_passed_samples(
        decomposed_file=args.decomposed_file,
        eval_results_file=args.eval_results,
        dataset_path=args.dataset_path,
    )

    if not samples:
        print("No samples to process.")
        return

    results = generate_unit_tests(
        samples=samples,
        config=config,
        output_dir=output_dir,
        resume=(not args.no_resume),
    )

    save_results(results, output_file)
    print("\nDone!")


if __name__ == "__main__":
    main()
