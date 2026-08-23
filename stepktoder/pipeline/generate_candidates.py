from __future__ import annotations

import sys
sys.set_int_max_str_digits(0)

import argparse
import ast
import copy
import json
import multiprocessing as mp
import os
import re
import textwrap
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from datasets import load_from_disk
from tqdm import tqdm

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def extract_python_code_block(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def strip_non_code_prefix(code: str) -> str:
    if not code:
        return ""
    lines = code.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    start = 0
    while start < len(lines):
        s = lines[start].lstrip()
        if not s:
            start += 1
            continue
        if s.startswith(("#", "import ", "from ", "class ", "def ")):
            break
        start += 1
    cleaned = "\n".join(lines[start:]).strip()
    cleaned = re.sub(r"```.*$", "", cleaned, flags=re.M).strip()
    return cleaned


def sanitize_python_module(raw_text: str) -> str:
    code = extract_python_code_block(raw_text)
    code = strip_non_code_prefix(code)
    return (code.rstrip() + "\n") if code.strip() else ""


def build_module_code(parsed_functions: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for f in parsed_functions or []:
        c = f.get("code", "")
        if c and c.strip():
            parts.append(textwrap.dedent(c).rstrip())
    return ("\n\n".join(parts).strip() + "\n") if parts else ""


def extract_global_prefix(module_code: str) -> str:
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


def extract_first_def_name(code: str) -> Optional[str]:
    if not code:
        return None
    m = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", code, flags=re.M)
    return m.group(1) if m else None


# =============================================================================
# Skeleton creation
# =============================================================================

def _stub_from_ast_node(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.FunctionDef):
        n = copy.deepcopy(node)
        n.body = [ast.Pass()]
        return ast.unparse(n).strip()
    if isinstance(node, ast.AsyncFunctionDef):
        n = copy.deepcopy(node)
        n.body = [ast.Pass()]
        return ast.unparse(n).strip()
    if isinstance(node, ast.ClassDef):
        c = copy.deepcopy(node)
        new_body: List[ast.stmt] = []
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn = copy.deepcopy(child)
                fn.body = [ast.Pass()]
                new_body.append(fn)
            elif isinstance(child, (ast.Assign, ast.AnnAssign)):
                new_body.append(copy.deepcopy(child))
        if not new_body:
            new_body = [ast.Pass()]
        c.body = new_body
        return ast.unparse(c).strip()
    return None


def make_stub_block(code_block: str) -> str:
    src = textwrap.dedent(code_block or "").strip()
    if not src:
        return ""
    try:
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stub = _stub_from_ast_node(node)
                return (stub + "\n") if stub else ""
    except SyntaxError:
        pass

    m = re.search(r"^\s*def\s+[A-Za-z_]\w*\s*\(.*", src, flags=re.M)
    if m:
        line = src[m.start(0):].splitlines()[0]
        return line.rstrip() + "\n    pass\n"
    return ""


def build_stub_module(parsed_functions: List[Dict[str, Any]]) -> str:
    full = build_module_code(parsed_functions)
    prefix = extract_global_prefix(full)

    stubs: List[str] = []
    seen_defs: set[str] = set()

    for pf in parsed_functions or []:
        block = pf.get("code", "") or ""
        stub = make_stub_block(block).strip("\n")
        if not stub:
            continue

        def_name = extract_first_def_name(stub) or ""
        key = def_name or stub.splitlines()[0].strip()
        if key in seen_defs:
            continue
        seen_defs.add(key)
        stubs.append(stub.strip())

    skeleton = (prefix + "\n\n".join(stubs)).strip() + "\n"
    return skeleton


# =============================================================================
# Prompting
# =============================================================================

_SYSTEM_PROMPT = (
    "You are an expert Python programmer. "
    "Return ONLY Python code. No Markdown, no explanation, no backticks."
)


def _apply_chat_template(tokenizer, system_msg: str, user_msg: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False)
        except Exception as e:
            # Some instruction/chat templates exist but reject system messages.
            # Keep this as a narrow fallback; normal Qwen/DeepSeek paths above
            # remain unchanged.
            if "System messages are not allowed" in str(e):
                merged_messages = [
                    {
                        "role": "user",
                        "content": system_msg.strip() + "\n\n" + user_msg.strip(),
                    }
                ]
                try:
                    return tokenizer.apply_chat_template(
                        merged_messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except TypeError:
                    return tokenizer.apply_chat_template(merged_messages, tokenize=False)
            raise

    return (
        "<|im_start|>system\n" + system_msg + "<|im_end|>\n"
        "<|im_start|>user\n" + user_msg + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def create_fill_skeleton_prompt(tokenizer, question: str, skeleton_code: str) -> str:
    user = (
        "Solve the following programming problem.\n\n"
        "You MUST implement the provided skeleton by replacing each `pass` with a correct implementation.\n"
        "Rules:\n"
        "- Keep all function/class names and signatures unchanged.\n"
        "- Do not remove any definitions.\n"
        "- Do not add new functions, methods, or classes.\n"
        "- Only fill the bodies of the provided definitions.\n"
        "- Return a single complete Python module.\n\n"
        "### problem\n"
        f"{question.strip()}\n\n"
        "### skeleton\n"
        f"{skeleton_code.rstrip()}\n"
    )
    return _apply_chat_template(tokenizer, _SYSTEM_PROMPT, user)


# =============================================================================
# Step labeling via unit tests
# =============================================================================

def _exec_and_run_tests_worker(module_code: str, tests_code: str, target_def_name: str, q: mp.Queue) -> None:
    import io as _io
    import sys as _sys
    import traceback as tb
    import types
    import unittest

    try:
        mod = types.ModuleType("candidate")
        mod.__dict__["__name__"] = "candidate"

        exec(module_code, mod.__dict__)
        exec(tests_code, mod.__dict__)

        suite = unittest.defaultTestLoader.loadTestsFromModule(mod)
        ntests = suite.countTestCases()
        if ntests <= 0:
            q.put({"ok": False, "ntests": 0, "called": False, "error": "No unittest tests discovered."})
            return

        target_code_obj = None
        if target_def_name:
            obj = mod.__dict__.get(target_def_name)
            if callable(obj) and hasattr(obj, "__code__"):
                target_code_obj = obj.__code__
            else:
                Sol = mod.__dict__.get("Solution")
                if Sol is not None and hasattr(Sol, target_def_name):
                    meth = getattr(Sol, target_def_name)
                    if callable(meth) and hasattr(meth, "__code__"):
                        target_code_obj = meth.__code__

        target_called = False
        called_names: set = set()

        def tracer(frame, event, arg):
            nonlocal target_called
            if event == "call":
                called_names.add(frame.f_code.co_name)
                if target_code_obj is not None and frame.f_code is target_code_obj:
                    target_called = True
            return None

        stream = _io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=0)

        _sys.settrace(tracer)
        try:
            result = runner.run(suite)
        finally:
            _sys.settrace(None)

        q.put({
            "ok": bool(result.wasSuccessful()),
            "ntests": ntests,
            "called": target_called if target_def_name else True,
            "called_functions": sorted(called_names),
            "output": stream.getvalue(),
        })

    except Exception:
        try:
            _sys.settrace(None)
        except Exception:
            pass
        q.put({"ok": False, "ntests": 0, "called": False, "error": tb.format_exc()})


def _run_tests_subprocess(module_code: str, tests_code: str, target_def_name: str, timeout_s: int) -> Dict[str, Any]:
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_exec_and_run_tests_worker, args=(module_code, tests_code, target_def_name, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.kill()
        p.join()
        return {"ok": False, "ntests": 0, "called": False, "error": f"timeout after {timeout_s}s"}
    if q.empty():
        return {"ok": False, "ntests": 0, "called": False, "error": "no result from subprocess"}
    return q.get()


def run_tests_for_step_label(module_code: str, tests_code: str, target_def_name: str, timeout_s: int) -> Tuple[Optional[int], str]:
    safe_module = strip_top_level_execution(module_code)
    res = _run_tests_subprocess(safe_module, tests_code, target_def_name, timeout_s)
    ntests = int(res.get("ntests", 0))
    err = res.get("error", "")

    if "timeout" in err:
        return None, err
    if ntests <= 0:
        return None, "no tests discovered"
    if res.get("ok", False):
        return 1, "passed"
    msg = res.get("output") or err or "failed"
    return 0, msg[:500]


# =============================================================================
# Function-level test execution
# =============================================================================

_ENTRYPOINT_NAMES = {"__init__", "solve", "main", "__starting_point"}


@dataclass
class TargetSpec:
    name: str
    kind: str  # "function" or "method"
    class_name: Optional[str] = None


def _pick_primary_method_name(cls_node: ast.ClassDef, fallback_name: Optional[str] = None) -> Optional[str]:
    method_names = [
        child.name
        for child in cls_node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if not method_names:
        return None
    if fallback_name and fallback_name in method_names:
        return fallback_name
    non_entry = [m for m in method_names if m not in _ENTRYPOINT_NAMES]
    if non_entry:
        return non_entry[0]
    return method_names[0]


def extract_target_spec_from_step(code_block: str, fallback_name: Optional[str] = None) -> Optional[TargetSpec]:
    src = textwrap.dedent(code_block or "").strip()
    if not src:
        if fallback_name:
            return TargetSpec(name=fallback_name, kind="function", class_name=None)
        return None

    try:
        tree = ast.parse(src)
    except SyntaxError:
        name = fallback_name or extract_first_def_name(src)
        return TargetSpec(name=name, kind="function", class_name=None) if name else None

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return TargetSpec(name=node.name, kind="function", class_name=None)

        if isinstance(node, ast.ClassDef):
            mname = _pick_primary_method_name(node, fallback_name=fallback_name)
            if mname:
                return TargetSpec(name=mname, kind="method", class_name=node.name)

    name = fallback_name or extract_first_def_name(src)
    return TargetSpec(name=name, kind="function", class_name=None) if name else None


def extract_candidate_impl_node(candidate_module_code: str, spec: TargetSpec) -> Tuple[Optional[ast.AST], str]:
    if spec is None:
        return None, "no_target_spec"

    src = (candidate_module_code or "").strip()
    if not src:
        return None, "candidate_target_not_found"

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None, "candidate_parse_error"

    if spec.kind == "function":
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == spec.name:
                return copy.deepcopy(node), "candidate_target_found"

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == spec.name:
                        return copy.deepcopy(child), "candidate_target_found"

        return None, "candidate_target_not_found"

    if spec.class_name:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == spec.class_name:
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == spec.name:
                        return copy.deepcopy(child), "candidate_target_found"

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == spec.name:
                    return copy.deepcopy(child), "candidate_target_found"

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == spec.name:
            return copy.deepcopy(node), "candidate_target_found"

    return None, "candidate_target_not_found"


def _make_raise_body(message: str) -> List[ast.stmt]:
    return [
        ast.Raise(
            exc=ast.Call(
                func=ast.Name(id="NotImplementedError", ctx=ast.Load()),
                args=[ast.Constant(value=message)],
                keywords=[],
            ),
            cause=None,
        )
    ]


def patch_gt_block_with_candidate(gt_block_code: str, spec: TargetSpec, candidate_impl: Optional[ast.AST]) -> Optional[str]:
    src = textwrap.dedent(gt_block_code or "").strip()
    if not src or spec is None:
        return None

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None

    replaced = False

    def _failing_version_from(node: ast.AST) -> ast.AST:
        new_node = copy.deepcopy(node)
        if isinstance(new_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            new_node.body = _make_raise_body(f"missing implementation for {spec.name}")
        return new_node

    for i, node in enumerate(tree.body):
        if spec.kind == "function" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == spec.name:
            tree.body[i] = copy.deepcopy(candidate_impl) if candidate_impl is not None else _failing_version_from(node)
            replaced = True
            break

        if isinstance(node, ast.ClassDef) and spec.kind == "method":
            class_match = (spec.class_name is None) or (node.name == spec.class_name)
            if not class_match:
                class_match = any(
                    isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == spec.name
                    for child in node.body
                )

            if class_match:
                for j, child in enumerate(node.body):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == spec.name:
                        node.body[j] = copy.deepcopy(candidate_impl) if candidate_impl is not None else _failing_version_from(child)
                        replaced = True
                        break
                if replaced:
                    break

    if not replaced:
        return None

    ast.fix_missing_locations(tree)
    try:
        return ast.unparse(tree).rstrip() + "\n"
    except Exception:
        return None


def replace_parsed_function_at_index(parsed_functions: List[Dict[str, Any]], step_index: int, new_code: str) -> Optional[List[Dict[str, Any]]]:
    updated = copy.deepcopy(parsed_functions)
    if step_index < 0 or step_index >= len(updated):
        return None
    updated[step_index]["code"] = new_code
    return updated


def build_local_eval_module_for_step(
    parsed_functions: List[Dict[str, Any]],
    step_index: int,
    candidate_module_code: str,
    spec: TargetSpec,
) -> Tuple[Optional[str], str]:
    if spec is None:
        return None, "no_target_spec"

    gt_block = (parsed_functions[step_index].get("code", "") or "").strip()
    if not gt_block:
        return None, "empty_gt_block"

    candidate_impl, status = extract_candidate_impl_node(candidate_module_code, spec)
    if status == "candidate_parse_error":
        return None, status

    patched_block = patch_gt_block_with_candidate(
        gt_block_code=gt_block,
        spec=spec,
        candidate_impl=candidate_impl,
    )
    if not patched_block:
        return None, "patch_failed"

    updated = replace_parsed_function_at_index(parsed_functions, step_index, patched_block)
    if updated is None:
        return None, "replace_failed"

    return build_module_code(updated), status


# =============================================================================
# Step signal summaries
# =============================================================================

def summarize_step_signal(labels: List[Optional[int]], masks: List[int]) -> Dict[str, Any]:
    supervised = 0
    observed = 0
    pos = 0
    neg = 0
    none = 0

    for m, lab in zip(masks, labels):
        if not m:
            continue
        supervised += 1
        if lab is None:
            none += 1
        elif lab == 1:
            observed += 1
            pos += 1
        elif lab == 0:
            observed += 1
            neg += 1

    return {
        "supervised": supervised,
        "observed": observed,
        "pos": pos,
        "neg": neg,
        "none": none,
        "mixed": bool(pos > 0 and neg > 0),
        "all_pos_observed": bool(observed > 0 and pos == observed),
        "all_neg_observed": bool(observed > 0 and neg == observed),
    }


def load_unit_tests_map(unit_tests_file: str) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    with open(unit_tests_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            tid = r.get("task_id")
            if tid is None:
                continue
            out[int(tid)] = r
    return out


def load_completed_tasks(output_jsonl: Path) -> Tuple[Set[int], int]:
    if not output_jsonl.exists():
        print("No existing candidate file found; starting fresh.")
        return set(), 0

    rows: List[Dict[str, Any]] = []
    completed: Set[int] = set()
    with output_jsonl.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("task_id") is None:
                continue
            rows.append(row)
            if row.get("generation_complete"):
                completed.add(int(row["task_id"]))

    retained = [row for row in rows if int(row["task_id"]) in completed]
    if len(retained) != len(rows):
        with output_jsonl.open("w", encoding="utf-8") as handle:
            for row in retained:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Discarded {len(rows) - len(retained)} rows from interrupted tasks.")
    print(f"Resuming with {len(completed)} tasks and {len(retained)} candidates complete.")
    return completed, len(retained)


# =============================================================================
# Candidate labeling
# =============================================================================

def label_candidate(
    candidate_code: str,
    task: Dict[str, Any],
    exec_timeout: int,
) -> Dict[str, Any]:
    rec_extra: Dict[str, Any] = {
        "step_names": None,
        "step_labels_local": None,
        "step_messages_local": None,
        "step_labels_integration": None,
        "step_messages_integration": None,
        "step_masks": None,
        "step_signal_local": None,
        "step_signal_integration": None,
    }

    try:
        t = ast.parse(candidate_code)
        defined = {n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        rec_extra["defined_top_level"] = sorted(list(defined))[:50]
    except Exception as e:
        rec_extra["defined_top_level"] = []
        rec_extra["parse_error"] = f"{type(e).__name__}: {e}"

    parsed_functions = task.get("parsed_functions", []) or []

    step_names: List[Optional[str]] = []
    masks: List[int] = []
    local_labels: List[Optional[int]] = []
    local_msgs: List[str] = []
    integration_labels: List[Optional[int]] = []
    integration_msgs: List[str] = []
    for step_idx, pf in enumerate(parsed_functions):
        has_test = bool(pf.get("has_valid_test", False))
        masks.append(1 if has_test else 0)

        spec = extract_target_spec_from_step(
            code_block=pf.get("code", "") or "",
            fallback_name=pf.get("name"),
        )
        step_names.append(spec.name if spec else (pf.get("name") or None))

        if not has_test:
            local_labels.append(None)
            local_msgs.append("masked")
            integration_labels.append(None)
            integration_msgs.append("masked")
            continue

        tests_lines = pf.get("generated_unit_tests", []) or []
        tests_code = "\n".join(tests_lines).strip() + "\n"

        target_def = spec.name if spec else (pf.get("name") or extract_first_def_name(pf.get("code", "") or "") or "")
        if not target_def:
            local_labels.append(None)
            local_msgs.append("no_target_def")
            integration_labels.append(None)
            integration_msgs.append("no_target_def")
            continue

        lab_integration, msg_integration = run_tests_for_step_label(
            module_code=candidate_code,
            tests_code=tests_code,
            target_def_name=target_def,
            timeout_s=exec_timeout,
        )
        integration_labels.append(lab_integration)
        integration_msgs.append(msg_integration)

        local_module_code, local_status = build_local_eval_module_for_step(
            parsed_functions=parsed_functions,
            step_index=step_idx,
            candidate_module_code=candidate_code,
            spec=spec,
        )

        if local_module_code is None:
            local_labels.append(None)
            local_msgs.append(local_status)
        else:
            lab_local, msg_local = run_tests_for_step_label(
                module_code=local_module_code,
                tests_code=tests_code,
                target_def_name=target_def,
                timeout_s=exec_timeout,
            )
            local_labels.append(lab_local)
            local_msgs.append(f"{local_status}: {msg_local}")

    rec_extra["step_names"] = step_names
    rec_extra["step_masks"] = masks

    rec_extra["step_labels_local"] = local_labels
    rec_extra["step_messages_local"] = local_msgs
    rec_extra["step_labels_integration"] = integration_labels
    rec_extra["step_messages_integration"] = integration_msgs

    rec_extra["step_signal_local"] = summarize_step_signal(local_labels, masks)
    rec_extra["step_signal_integration"] = summarize_step_signal(integration_labels, masks)

    return rec_extra


# =============================================================================
# Main
# =============================================================================

@dataclass
class LLMConfig:
    model: str
    dtype: Optional[str]
    tensor_parallel_size: int
    gpu_memory_utilization: float
    max_model_len: int
    prompt_margin: int
    max_tokens: int
    temperature: float
    top_p: float
    batch_size: int
    seed: int
    num_candidates: int


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate and locally label eight on-policy candidates per task."
    )
    ap.add_argument("--unit-tests-file", required=True)
    ap.add_argument("--dataset-path", default="data/taco/train")

    ap.add_argument("--output-file", required=True)

    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)

    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--prompt-margin", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--num-candidates", type=int, default=8)
    ap.add_argument("--exec-timeout", type=int, default=10)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    unit_map = load_unit_tests_map(args.unit_tests_file)
    task_ids = sorted(unit_map.keys())

    print(f"Loaded unit tests for {len(task_ids)} tasks from {args.unit_tests_file}")

    dataset = load_from_disk(args.dataset_path)
    print(f"Loaded dataset with {len(dataset)} rows")

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.no_resume:
        completed_tasks: Set[int] = set()
        total_written = 0
        out_path.open("w").close()
    else:
        completed_tasks, total_written = load_completed_tasks(out_path)

    from vllm import LLM, SamplingParams

    llm_cfg = LLMConfig(
        model=args.model,
        dtype=(None if args.dtype in ("", "none", "None") else args.dtype),
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        prompt_margin=args.prompt_margin,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        seed=args.seed,
        num_candidates=args.num_candidates,
    )

    llm_kwargs = dict(
        model=llm_cfg.model,
        trust_remote_code=True,
        seed=llm_cfg.seed,
        tensor_parallel_size=llm_cfg.tensor_parallel_size,
        max_model_len=llm_cfg.max_model_len,
        gpu_memory_utilization=llm_cfg.gpu_memory_utilization,
        enforce_eager=True,
    )
    if llm_cfg.dtype:
        llm_kwargs["dtype"] = llm_cfg.dtype

    print("Initializing vLLM with:", {k: v for k, v in llm_kwargs.items() if k != "trust_remote_code"})
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    safe_prompt_limit = llm_cfg.max_model_len - llm_cfg.max_tokens - llm_cfg.prompt_margin
    if safe_prompt_limit < 768:
        raise ValueError(
            f"Prompt budget too small: {safe_prompt_limit}. "
            f"Increase --max-model-len or decrease --max-tokens/--prompt-margin."
        )

    sampling = SamplingParams(
        n=llm_cfg.num_candidates,
        temperature=llm_cfg.temperature,
        top_p=llm_cfg.top_p,
        max_tokens=llm_cfg.max_tokens,
    )

    jobs = [task_id for task_id in task_ids if task_id not in completed_tasks]
    print(
        f"Total tasks: {len(task_ids)}, already done: {len(task_ids) - len(jobs)}, "
        f"remaining: {len(jobs)}"
    )

    if not jobs:
        print("All tasks already processed.")
        return

    def iter_batches(xs: List[Any], bs: int) -> Iterable[List[Any]]:
        for i in range(0, len(xs), bs):
            yield xs[i : i + bs]

    batches = list(iter_batches(jobs, llm_cfg.batch_size))

    with out_path.open("a", encoding="utf-8") as fout:
        for batch_idx, batch in enumerate(tqdm(batches, desc="Generating candidates")):
            prompts: List[str] = []
            metas: List[Dict[str, Any]] = []

            for tid in batch:
                task = unit_map[tid]
                parsed_functions = task.get("parsed_functions", []) or []
                skeleton = build_stub_module(parsed_functions)

                try:
                    q = (dataset[tid].get("question") or "").strip()
                except Exception:
                    q = ""

                prompt = create_fill_skeleton_prompt(tokenizer, q, skeleton)

                ptoks = len(tokenizer.encode(prompt))
                if ptoks > safe_prompt_limit:
                    sk_lines = skeleton.splitlines()
                    keep = max(20, int(len(sk_lines) * safe_prompt_limit / max(ptoks, 1)))
                    skeleton_trunc = "\n".join(sk_lines[:keep]).rstrip() + "\n"
                    prompt = create_fill_skeleton_prompt(tokenizer, q, skeleton_trunc)

                ptoks = len(tokenizer.encode(prompt))
                if ptoks > safe_prompt_limit:
                    q_budget = max(64, safe_prompt_limit - len(tokenizer.encode(skeleton)) - 200)
                    q_ids = tokenizer.encode(q)
                    if len(q_ids) > q_budget:
                        q = tokenizer.decode(q_ids[:q_budget])
                    prompt = create_fill_skeleton_prompt(tokenizer, q, skeleton)

                ptoks = len(tokenizer.encode(prompt))
                if ptoks > safe_prompt_limit:
                    prompt_ids = tokenizer.encode(prompt)
                    prompt = tokenizer.decode(prompt_ids[:safe_prompt_limit])

                prompts.append(prompt)
                metas.append({
                    "task_id": tid,
                    "question": q,
                    "skeleton": skeleton,
                })

            outs = llm.generate(prompts, sampling)

            for meta, out in zip(metas, outs):
                task = unit_map[meta["task_id"]]
                candidate_recs: List[Dict[str, Any]] = []

                generated_outputs = out.outputs if getattr(out, "outputs", None) else []

                for cand_idx, cand in enumerate(generated_outputs):
                    raw = cand.text if hasattr(cand, "text") else ""
                    candidate_code = sanitize_python_module(raw)

                    rec: Dict[str, Any] = {
                        "task_id": meta["task_id"],
                        "prompt": meta["question"],
                        "answer": candidate_code,
                        "skeleton": meta["skeleton"],
                        "llm_config": asdict(llm_cfg),
                        "candidate_index": cand_idx,
                    }

                    rec.update(
                        label_candidate(
                            candidate_code=candidate_code,
                            task=task,
                            exec_timeout=args.exec_timeout,
                        )
                    )
                    candidate_recs.append(rec)

                if not candidate_recs:
                    candidate_recs = [{
                        "task_id": meta["task_id"],
                        "prompt": meta["question"],
                        "answer": "",
                        "skeleton": meta["skeleton"],
                        "llm_config": asdict(llm_cfg),
                        "step_names": None,
                        "step_labels_local": None,
                        "step_messages_local": None,
                        "step_labels_integration": None,
                        "step_messages_integration": None,
                        "step_masks": None,
                        "step_signal_local": None,
                        "step_signal_integration": None,
                        "defined_top_level": [],
                        "parse_error": "no_model_outputs",
                        "candidate_index": 0,
                    }]

                for index, record in enumerate(candidate_recs):
                    record["num_candidates_generated"] = len(generated_outputs)
                    record["generation_complete"] = index == len(candidate_recs) - 1
                fout.write(
                    "".join(
                        json.dumps(record, ensure_ascii=False) + "\n"
                        for record in candidate_recs
                    )
                )
                fout.flush()
                completed_tasks.add(meta["task_id"])
                total_written += len(candidate_recs)

            print(f"Batch {batch_idx + 1}/{len(batches)}: {total_written} candidates written")

    print(f"Done. Wrote {total_written} candidates to {out_path}")


if __name__ == "__main__":
    main()
