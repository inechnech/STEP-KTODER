import sys
sys.set_int_max_str_digits(0)

import argparse
import io
import json
import re
import textwrap
import traceback
import multiprocessing as mp
from pathlib import Path
from typing import Any, Dict, List
from collections import Counter

def build_module_code(parsed_functions: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for f in parsed_functions or []:
        c = f.get("code", "")
        if c and c.strip():
            parts.append(textwrap.dedent(c).rstrip())
    return ("\n\n".join(parts).strip() + "\n") if parts else ""


def strip_top_level_execution(module_code: str) -> str:
    """Remove if-main blocks and bare main()/__starting_point() calls."""
    lines = module_code.splitlines()
    out = []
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


def extract_first_def_name(code: str) -> str:
    if not code:
        return ""
    m = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", code, flags=re.M)
    if m:
        return m.group(1)
    m2 = re.search(r"^\s+def\s+([A-Za-z_]\w*)\s*\(", code, flags=re.M)
    return m2.group(1) if m2 else ""


# ---------------------------------------------------------------------
# Worker: run tests and trace target call
# ---------------------------------------------------------------------

def _worker(module_code: str, tests_code: str, target_def_name: str, q: mp.Queue) -> None:
    import types
    import unittest
    import sys as _sys

    try:
        mod = types.ModuleType("candidate")
        mod.__dict__["__name__"] = "candidate"

        exec(module_code, mod.__dict__)
        exec(tests_code, mod.__dict__)

        suite = unittest.defaultTestLoader.loadTestsFromModule(mod)
        ntests = suite.countTestCases()
        if ntests <= 0:
            q.put({"ok": False, "ntests": 0, "called": False, "error": "no tests discovered"})
            return

        # Resolve target code object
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

        called = False

        def tracer(frame, event, arg):
            nonlocal called
            if event == "call" and target_code_obj is not None:
                if frame.f_code is target_code_obj:
                    called = True
            return None

        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=0)

        _sys.settrace(tracer)
        try:
            result = runner.run(suite)
        finally:
            _sys.settrace(None)

        q.put({
            "ok": bool(result.wasSuccessful()),
            "ntests": ntests,
            "called": bool(called) if target_def_name else True,
            "output": stream.getvalue(),
        })
    except Exception:
        q.put({
            "ok": False,
            "ntests": 0,
            "called": False,
            "error": traceback.format_exc(),
        })


def run_clean_validation(module_code: str, tests_code: str, target_def_name: str, timeout_s: int) -> Dict[str, Any]:
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_worker, args=(module_code, tests_code, target_def_name, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.kill()
        return {"ok": False, "ntests": 0, "called": False, "error": f"timeout after {timeout_s}s"}
    if q.empty():
        return {"ok": False, "ntests": 0, "called": False, "error": "no result"}
    return q.get()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--exec-timeout", type=int, default=10)
    args = ap.parse_args()

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    entries = []
    with open(args.input, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {args.input}:{line_number}") from exc
    stats = Counter()

    for entry in entries:
        pfs = entry.get("parsed_functions", []) or []
        module_code = build_module_code(pfs)
        module_code = strip_top_level_execution(module_code)

        for pf in pfs:
            if pf.get("unit_tests_status") != "accepted":
                continue
            tests_lines = pf.get("generated_unit_tests", []) or []
            tests_code = "\n".join(tests_lines).rstrip() + "\n"
            target_def = extract_first_def_name(pf.get("code","") or "") or pf.get("name","")

            res = run_clean_validation(module_code, tests_code, target_def, args.exec_timeout)
            if res.get("ok", False) and res.get("called", True):
                stats["still_ok"] += 1
                pf["revalidated_ok"] = True
            else:
                stats["invalidated"] += 1
                pf["revalidated_ok"] = False
                pf["has_valid_test"] = False
                pf["step_label"] = None
                pf["unit_tests_status"] = "invalid_on_clean_run"
                pf["unit_tests_validation_msg"] = (
                    "Invalid on clean revalidation: " +
                    (res.get("error") or res.get("output") or "unknown")
                )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Wrote cleaned file -> {out_path}")
    print("Stats:", dict(stats))


if __name__ == "__main__":
    main()
