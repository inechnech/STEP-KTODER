import sys
sys.set_int_max_str_digits(0)

import ast
import json
import re
import argparse
import os
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional, List, Dict, Any
from dataclasses import dataclass, asdict

from datasets import load_from_disk
from tqdm import tqdm

QWEN_SYSTEM_PROMPT = (
    "You are an expert Python refactoring assistant. "
    "Your task is to decompose a Python solution into semantically meaningful top-level helper functions "
    "while preserving exact behavior and the exact required interface. "
    "When the solution contains distinct logical stages, decompose it into multiple helper functions "
    "rather than leaving everything inside one large function. "
    "Do not invent trivial helpers or change the algorithm unnecessarily. "
    "Follow the requested XML schema exactly. "
    "Return ONLY valid XML. No explanations."
)

QWEN_STOP_TOKENS = ['<|endoftext|>', '<|im_end|>']

TESTS_PLACEHOLDER = """# Tests will be generated later in a separate step.
# Do not add assert statements in this stage.
"""


DECOMPOSE_PROMPT_FUNCTION_PLAIN = '''Refactor the following Python solution into structured XML with multiple <function> blocks.

Goal:
- Decompose into helper functions where useful.
- Preserve behavior exactly.
- Keep the required entrypoint unchanged (same name and signature).

Required entrypoint (must appear EXACTLY in your code):
```python
{required_entrypoint_line}
```

Rules:
1. Do NOT introduce class Solution (this is a plain function problem).
2. Do NOT read from stdin or print output.
3. Do NOT include any top-level execution (no main(), no __starting_point(), no if __name__ == "__main__": ...).
4. Put helper functions ABOVE the required entrypoint.
5. Each function definition must be in its own <function> block.
6. The <code> section should contain exactly ONE def statement (or one class).
7. Copy all original imports at the very top of the FIRST <code> block.
8. Do NOT add unit tests yet: keep <tests> as placeholder comments.
9. Do NOT define nested functions inside another function or method. Every helper must be top-level and placed in its own <function> block.
10. When all <code> blocks are concatenated in order, the result must be a valid standalone Python solution with exactly the same behavior as the original.
11. When the solution contains distinct logical stages, decompose it into multiple semantically meaningful helper functions.
12. Avoid returning a single large function unless decomposition is genuinely unnecessary.
13. Do not invent trivial helpers just to increase the number of functions.

XML format:
<function name="...">
<docstring>...</docstring>
<tests>
{tests_placeholder}
</tests>
<code>
... code here ...
</code>
</function>

Problem:
{problem_description}

Original solution:
```python
{ground_truth_solution}
```

Refactored XML format (ONLY XML):
'''

DECOMPOSE_PROMPT_FUNCTION_CLASS = '''Refactor the following Python solution into structured XML with multiple <function> blocks.

Goal:
- Produce a clean functional decomposition into helper functions.
- Preserve behavior exactly.
- Keep class Solution and keep the original method name + signature unchanged.

Required entrypoint (must appear EXACTLY in your code inside class Solution):
```python
{required_entrypoint_line}
```

Rules:
1. Do NOT read from stdin or print output.
2. Do NOT define/call main().
3. Do NOT include any top-level execution (no `if __name__ == "__main__": ...`, no `__starting_point()`, no calling the method).
4. Put helper functions OUTSIDE the class and place them ABOVE `class Solution`.
5. Each function/class definition must be in its own <function> block.
6. The <code> section must contain exactly ONE def or ONE class (never multiple in one block).
7. Copy all original imports at the very top of the FIRST <code> block.
8. Do NOT add unit tests yet: keep <tests> as placeholder comments.
9. Do NOT define nested functions inside another function or method. Every helper must be top-level and placed in its own <function> block.
10. When all <code> blocks are concatenated in order, the result must be a valid standalone Python solution with exactly the same behavior as the original.
11. When the solution contains distinct logical stages, decompose it into multiple semantically meaningful helper functions.
12. Avoid returning a single large function unless decomposition is genuinely unnecessary.
13. Do not invent trivial helpers just to increase the number of functions.

XML format:
<function name="...">
<docstring>...</docstring>
<tests>
{tests_placeholder}
</tests>
<code>
... code here ...
</code>
</function>

Problem:
{problem_description}

Original solution:
```python
{ground_truth_solution}
```

Refactored XML format (ONLY XML):
'''

REPAIR_PROMPT = '''Fix the XML refactoring output below.

## Critical Requirements

1. ENTRYPOINT: The output code MUST contain this exact line (copy exactly):
   {required_entrypoint_line}

2. XML STRUCTURE: Each function must be in its own <function> block.
   - WRONG: Multiple defs inside one <code> section
   - RIGHT: One def per <function> block

## Additional Constraints

3. Do NOT introduce or remove class Solution unless the original required it.
4. Do NOT rename functions/methods.
5. Keep <tests> as placeholder comments (no asserts).

## XML to Fix

{bad_xml}

## Return ONLY the corrected XML (no explanation):
'''


# =============================================================================
# Helpers: detect class Solution + extract required entrypoint line
# =============================================================================

_CLASS_SOLUTION_RE = re.compile(r'^\s*class\s+Solution\b', re.M)
_DEF_LINE_START_RE = re.compile(r'^\s*def\s+[A-Za-z_]\w*\s*\(', re.M)

def has_class_solution(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except Exception:
        return False
    return any(isinstance(node, ast.ClassDef) and node.name == "Solution" for node in tree.body)


def normalize_sig_line(line: str) -> str:
    return re.sub(r'\s+', '', (line or '').strip())


def _grab_full_def_signature(code: str, start_idx: int) -> Optional[str]:
    if start_idx < 0 or start_idx >= len(code):
        return None

    line_start = code.rfind('\n', 0, start_idx)
    line_start = 0 if line_start == -1 else line_start + 1

    i = start_idx
    paren_depth = 0
    while i < len(code):
        ch = code[i]
        if ch == '(':
            paren_depth += 1
        elif ch == ')':
            paren_depth = max(0, paren_depth - 1)
        elif ch == ':':
            if paren_depth == 0:
                return code[line_start:i + 1].rstrip('\n')
        i += 1
    return None


def _find_class_solution_block(code: str) -> Optional[tuple]:
    m = _CLASS_SOLUTION_RE.search(code)
    if not m:
        return None

    class_line_start = code.rfind('\n', 0, m.start())
    class_line_start = 0 if class_line_start == -1 else class_line_start + 1

    class_line_end = code.find('\n', class_line_start)
    if class_line_end == -1:
        class_line_end = len(code)

    class_line = code[class_line_start:class_line_end]
    class_indent = len(class_line) - len(class_line.lstrip(' \t'))

    nl = code.find('\n', m.end())
    class_body_start = len(code) if nl == -1 else nl + 1

    return (m.start(), class_body_start, class_indent)


def _find_method_in_class(code: str, class_body_start: int, class_indent: int, method_name: str) -> Optional[str]:
    patt = re.compile(rf'^\s*def\s+{re.escape(method_name)}\s*\(', re.M)
    body = code[class_body_start:]
    for mm in patt.finditer(body):
        line_start = body.rfind('\n', 0, mm.start())
        line_start = 0 if line_start == -1 else line_start + 1
        line_end = body.find('\n', line_start)
        if line_end == -1:
            line_end = len(body)
        line = body[line_start:line_end]
        indent = len(line) - len(line.lstrip(' \t'))
        if indent <= class_indent:
            continue
        sig = _grab_full_def_signature(body, mm.start())
        if sig:
            return sig
    return None


def _find_first_method_in_class(code: str, class_body_start: int, class_indent: int) -> Optional[str]:
    body = code[class_body_start:]
    for mm in _DEF_LINE_START_RE.finditer(body):
        line_start = body.rfind('\n', 0, mm.start())
        line_start = 0 if line_start == -1 else line_start + 1
        line_end = body.find('\n', line_start)
        if line_end == -1:
            line_end = len(body)
        line = body[line_start:line_end]
        indent = len(line) - len(line.lstrip(' \t'))
        if indent <= class_indent:
            continue
        sig = _grab_full_def_signature(body, mm.start())
        if sig:
            return sig
    return None


def _node_start_index(code: str, lineno: int, col: int) -> int:
    lines = code.splitlines(True)
    return sum(len(x) for x in lines[:lineno - 1]) + col


def _find_toplevel_def_by_name(code: str, fn_name: str) -> Optional[str]:
    # AST-first (top-level only), regex fallback
    try:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
                start = _node_start_index(code, node.lineno, node.col_offset)
                sig = _grab_full_def_signature(code, start)
                if sig:
                    return sig
    except Exception:
        pass

    patt = re.compile(rf'^\s*def\s+{re.escape(fn_name)}\s*\(', re.M)
    m = patt.search(code)
    if not m:
        return None
    return _grab_full_def_signature(code, m.start())


def _find_first_toplevel_def(code: str) -> Optional[str]:
    # AST-first (top-level only), regex fallback
    try:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = _node_start_index(code, node.lineno, node.col_offset)
                sig = _grab_full_def_signature(code, start)
                if sig:
                    return sig
    except Exception:
        pass

    m = _DEF_LINE_START_RE.search(code)
    if not m:
        return None
    return _grab_full_def_signature(code, m.start())


def extract_required_entrypoint_line(
    ground_truth_solution: str,
    input_output: Optional[Dict[str, Any]] = None
) -> Tuple[str, str]:
    code = ground_truth_solution or ""

    fn_name = None
    if input_output and isinstance(input_output, dict):
        fn_name = input_output.get('fn_name') or None
        if isinstance(fn_name, str):
            fn_name = fn_name.strip() or None

    if has_class_solution(code):
        info = _find_class_solution_block(code)
        if info:
            _, class_body_start, class_indent = info
            if fn_name:
                sig = _find_method_in_class(code, class_body_start, class_indent, fn_name)
                if sig:
                    return "class", sig
            sig = _find_first_method_in_class(code, class_body_start, class_indent)
            if sig:
                return "class", sig
        return "class", "    def solve(self, *args, **kwargs):"

    if fn_name:
        sig = _find_toplevel_def_by_name(code, fn_name)
        if sig:
            return "plain", sig

    sig = _find_first_toplevel_def(code)
    if sig:
        return "plain", sig

    return "plain", "def solve(*args, **kwargs):"


def interface_ok(
    kind: str,
    required_entrypoint_line: str,
    original_has_class: bool,
    concatenated_code: str
) -> bool:
    code = concatenated_code or ""

    gen_has_class = has_class_solution(code)
    if original_has_class and not gen_has_class:
        return False
    if (not original_has_class) and gen_has_class:
        return False

    req_norm = normalize_sig_line(required_entrypoint_line)
    code_norm = normalize_sig_line(code)
    return req_norm in code_norm


# =============================================================================
# XML parsing utilities
# =============================================================================

def extract_xml_content(text: str) -> str:
    start = text.find('<function')
    end = text.rfind('</function>')
    if start != -1 and end != -1:
        return text[start:end + len('</function>')]
    return text


def validate_generation(generated_text: str) -> Tuple[bool, str]:
    non_whitespace = generated_text.replace('\n', '').replace(' ', '').replace('\t', '')
    if len(non_whitespace) < 50:
        return False, f"Degenerate output (only {len(non_whitespace)} non-whitespace chars)"
    if len(set(non_whitespace)) < 15:
        return False, "Degenerate output (too few unique characters)"
    if '<function name="' not in generated_text and "<function name='" not in generated_text:
        return False, 'No <function name="..."> tag found'
    if '</function>' not in generated_text:
        return False, "No </function> closing tag found"

    function_pattern = r'<function\s+name=["\']([^"\']+)["\']>(.*?)</function>'
    matches = re.findall(function_pattern, generated_text, re.DOTALL)
    if not matches:
        return False, "Could not parse any complete function blocks"

    for name, content in matches:
        if '<docstring>' not in content or '</docstring>' not in content:
            return False, f"Function '{name}' missing docstring section"
        if '<tests>' not in content or '</tests>' not in content:
            return False, f"Function '{name}' missing tests section"
        if '<code>' not in content or '</code>' not in content:
            return False, f"Function '{name}' missing code section"

        code_match = re.search(r'<code>(.*?)</code>', content, re.DOTALL)
        if code_match:
            code_content = code_match.group(1).strip()
            if len(code_content) < 10:
                return False, f"Function '{name}' has empty code section"
            if ('def ' not in code_content) and ('class ' not in code_content):
                return False, f"Function '{name}' code section has no def/class"

    return True, "Valid"


def parse_generated_functions(generated_text: str) -> List[dict]:
    functions = []
    xml_content = extract_xml_content(generated_text)
    function_pattern = r'<function\s+name=["\']([^"\']+)["\']>(.*?)</function>'
    matches = re.findall(function_pattern, xml_content, re.DOTALL)

    for name, content in matches:
        func_info = {"name": name}
        docstring_match = re.search(r'<docstring>(.*?)</docstring>', content, re.DOTALL)
        func_info["docstring"] = docstring_match.group(1).strip() if docstring_match else None

        tests_match = re.search(r'<tests>(.*?)</tests>', content, re.DOTALL)
        func_info["tests"] = tests_match.group(1).strip() if tests_match else None

        code_match = re.search(r'<code>(.*?)</code>', content, re.DOTALL)
        func_info["code"] = code_match.group(1).strip() if code_match else None

        functions.append(func_info)

    return functions


def concatenate_code_blocks(parsed_functions: List[dict]) -> str:
    parts = []
    for f in parsed_functions:
        if f.get("code"):
            parts.append(f["code"].rstrip() + "\n")
    return "\n".join(parts).strip() + "\n"


# =============================================================================
# Data helpers
# =============================================================================

def get_first_valid_solution(solutions_json: Any) -> Optional[str]:
    if not solutions_json:
        return None
    try:
        solutions = json.loads(solutions_json) if isinstance(solutions_json, str) else solutions_json
        if isinstance(solutions, list) and len(solutions) > 0:
            return solutions[0]
        return None
    except (json.JSONDecodeError, TypeError):
        return None


def safe_parse_input_output(sample: dict) -> Optional[dict]:
    io = sample.get("input_output")
    if not io:
        return None
    try:
        return json.loads(io) if isinstance(io, str) else io
    except (json.JSONDecodeError, TypeError):
        return None


def has_function_interface(input_output: Optional[dict], starter_code: Optional[str]) -> bool:
    fn_name = input_output.get("fn_name") if isinstance(input_output, dict) else None
    return bool(isinstance(fn_name, str) and fn_name.strip()) or bool(
        starter_code and starter_code.strip()
    )


# =============================================================================
# Generation config
# =============================================================================

@dataclass
class GenerationConfig:
    model_name: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 4096
    seed: int = 42
    repetition_penalty: float = 1.0
    batch_size: int = 16
    tensor_parallel_size: int = 2
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.90


def create_qwen_prompt(system_prompt: str, user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def create_decompose_prompt(
    problem_description: str,
    ground_truth_solution: str,
    starter_code: Optional[str],
    input_output: Optional[dict],
) -> Tuple[Optional[str], Dict[str, Any]]:
    requirement: Dict[str, Any] = {
        "original_has_class_solution": has_class_solution(ground_truth_solution),
        "kind": None,
        "required_entrypoint_line": None,
    }

    if not has_function_interface(input_output, starter_code):
        requirement["skip_reason"] = "non_function_interface"
        return None, requirement

    kind, req_line = extract_required_entrypoint_line(
        ground_truth_solution,
        input_output,
    )
    requirement["kind"] = kind
    requirement["required_entrypoint_line"] = req_line

    if kind == "class":
        raw_prompt = DECOMPOSE_PROMPT_FUNCTION_CLASS.format(
            problem_description=problem_description,
            ground_truth_solution=ground_truth_solution,
            required_entrypoint_line=req_line,
            tests_placeholder=TESTS_PLACEHOLDER.strip(),
        )
    else:
        raw_prompt = DECOMPOSE_PROMPT_FUNCTION_PLAIN.format(
            problem_description=problem_description,
            ground_truth_solution=ground_truth_solution,
            required_entrypoint_line=req_line,
            tests_placeholder=TESTS_PLACEHOLDER.strip(),
        )

    chat_prompt = create_qwen_prompt(QWEN_SYSTEM_PROMPT, raw_prompt)
    return chat_prompt, requirement


# =============================================================================
# Checkpointing
# =============================================================================

def load_checkpoint(checkpoint_path: Path) -> dict:
    if checkpoint_path.exists():
        with open(checkpoint_path, "r") as f:
            return json.load(f)
    return {"processed_indices": [], "results": []}


def save_checkpoint(checkpoint_path: Path, processed_indices: list, results: list):
    with open(checkpoint_path, "w") as f:
        json.dump({
            "processed_indices": processed_indices,
            "results": results,
            "last_updated": datetime.now().isoformat()
        }, f, indent=2)


# =============================================================================
# Main generation loop
# =============================================================================

def generate_decompositions(
    dataset,
    config: GenerationConfig,
    output_dir: Path,
    resume: bool = True,
) -> list:
    checkpoint_path = output_dir / "checkpoint.json"

    if resume:
        checkpoint = load_checkpoint(checkpoint_path)
        processed_indices = set(checkpoint["processed_indices"])
        results = checkpoint["results"]

        print(f"Resuming from checkpoint: {len(processed_indices)} samples already processed")
    else:
        processed_indices = set()
        results = []

    valid_indices = []
    print("Scanning dataset for valid ground truth solutions...")

    for i in range(len(dataset)):
        sample = dataset[i]
        solution = get_first_valid_solution(sample.get("solutions"))

        if not solution or len(solution.strip()) <= 10:
            continue

        input_output = safe_parse_input_output(sample)
        starter_code = sample.get("starter_code", "")

        if not has_function_interface(input_output, starter_code):
            continue

        valid_indices.append(i)


    print(f"Targeting {len(valid_indices)} valid samples")

    indices_to_process = [i for i in valid_indices if i not in processed_indices]

    if not indices_to_process:
        print("All target samples already processed!")
        return results

    print(f"Samples remaining to process: {len(indices_to_process)}")

    print(f"Initializing vLLM with model: {config.model_name}")
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=config.model_name,
        trust_remote_code=True,
        seed=config.seed,
        tensor_parallel_size=config.tensor_parallel_size,
        max_model_len=config.max_model_len,
        gpu_memory_utilization=config.gpu_memory_utilization,
        enforce_eager=True,
    )

    tokenizer = llm.get_tokenizer()
    safe_token_limit = config.max_model_len - config.max_tokens - 200

    sampling_params = SamplingParams(
        temperature=config.temperature,
        top_p=config.top_p,
        max_tokens=config.max_tokens,
        repetition_penalty=config.repetition_penalty,
        stop=QWEN_STOP_TOKENS,
    )

    num_batches = (len(indices_to_process) + config.batch_size - 1) // config.batch_size

    for batch_idx in tqdm(range(num_batches), desc="Processing batches"):
        batch_start = batch_idx * config.batch_size
        batch_end = min(batch_start + config.batch_size, len(indices_to_process))
        batch_indices = indices_to_process[batch_start:batch_end]

        batch_samples = [dataset[i] for i in batch_indices]
        batch_solutions = [get_first_valid_solution(s.get("solutions")) for s in batch_samples]

        batch_prompts = []
        batch_requirements = []
        valid_batch_indices = []
        valid_batch_samples = []
        valid_batch_solutions = []

        for idx, s, solution in zip(batch_indices, batch_samples, batch_solutions):
            input_output = safe_parse_input_output(s)
            starter_code = s.get("starter_code", "")

            prompt, requirement = create_decompose_prompt(
                problem_description=s["question"],
                ground_truth_solution=solution,
                starter_code=starter_code,
                input_output=input_output,
            )

            if prompt is None:
                results.append({
                    "dataset_index": idx,
                    "difficulty": s.get("difficulty", "unknown"),
                    "problem_id": s.get("problem_id", idx),
                    "question": (s["question"][:100] + "..."),
                    "ground_truth_solution": (solution[:100] + "..."),
                    "prompt": "SKIPPED - non-function interface",
                    "generated_solution": "",
                    "parsed_functions": [],
                    "num_functions_generated": 0,
                    "is_valid_format": False,
                    "interface_ok": False,
                    "validation_reason": requirement.get("skip_reason", "non_function_interface"),
                    "requirement": requirement,
                    "generation_config": asdict(config),
                })
                processed_indices.add(idx)
                continue

            token_count = len(tokenizer.encode(prompt))

            if token_count > safe_token_limit:
                results.append({
                    "dataset_index": idx,
                    "difficulty": s.get("difficulty", "unknown"),
                    "problem_id": s.get("problem_id", idx),
                    "question": (s["question"][:100] + "..."),
                    "ground_truth_solution": (solution[:100] + "..."),
                    "prompt": "SKIPPED - prompt too long",
                    "generated_solution": "",
                    "parsed_functions": [],
                    "num_functions_generated": 0,
                    "is_valid_format": False,
                    "interface_ok": False,
                    "validation_reason": f"Skipped: prompt too long ({token_count} > {safe_token_limit})",
                    "requirement": requirement,
                    "generation_config": asdict(config),
                })
                processed_indices.add(idx)
                continue

            batch_prompts.append(prompt)
            batch_requirements.append(requirement)
            valid_batch_indices.append(idx)
            valid_batch_samples.append(s)
            valid_batch_solutions.append(solution)

        if not batch_prompts:
            continue

        outputs = llm.generate(batch_prompts, sampling_params)

        repair_prompts = []
        repair_meta = []
        batch_results = []

        for idx, sample, solution, output, requirement in zip(
            valid_batch_indices, valid_batch_samples, valid_batch_solutions, outputs, batch_requirements
        ):
            generated_text = output.outputs[0].text
            cleaned_xml = extract_xml_content(generated_text)
            is_valid, reason = validate_generation(cleaned_xml)
            parsed = parse_generated_functions(cleaned_xml) if is_valid else []
            concatenated = concatenate_code_blocks(parsed) if parsed else ""

            iface_ok = is_valid and interface_ok(
                kind=requirement["kind"] or "plain",
                required_entrypoint_line=requirement["required_entrypoint_line"] or "",
                original_has_class=requirement["original_has_class_solution"],
                concatenated_code=concatenated
            )

            res = {
                "dataset_index": idx,
                "difficulty": sample.get("difficulty", "unknown"),
                "problem_id": sample.get("problem_id", idx),
                "question": sample["question"],
                "ground_truth_solution": solution,
                "starter_code": sample.get("starter_code", ""),
                "generated_solution": cleaned_xml,
                "parsed_functions": parsed,
                "num_functions_generated": len(parsed),
                "is_valid_format": is_valid,
                "interface_ok": iface_ok,
                "requirement": requirement
            }
            batch_results.append(res)

            if is_valid and not iface_ok:
                repair_txt = REPAIR_PROMPT.format(
                    required_entrypoint_line=requirement["required_entrypoint_line"],
                    bad_xml=cleaned_xml
                )
                repair_prompts.append(create_qwen_prompt(QWEN_SYSTEM_PROMPT, repair_txt))
                repair_meta.append((len(batch_results) - 1, requirement))

        if repair_prompts:
            rep_outs = llm.generate(repair_prompts, sampling_params)
            for (res_idx, req), out in zip(repair_meta, rep_outs):
                rep_xml = extract_xml_content(out.outputs[0].text)
                v, _ = validate_generation(rep_xml)
                if v:
                    parsed = parse_generated_functions(rep_xml)
                    code = concatenate_code_blocks(parsed)
                    if interface_ok(req["kind"], req["required_entrypoint_line"], req["original_has_class_solution"], code):
                        batch_results[res_idx]["generated_solution"] = rep_xml
                        batch_results[res_idx]["parsed_functions"] = parsed
                        batch_results[res_idx]["num_functions_generated"] = len(parsed)
                        batch_results[res_idx]["interface_ok"] = True
                        batch_results[res_idx]["repaired"] = True

        for r in batch_results:
            results.append(r)
            processed_indices.add(r["dataset_index"])

        if (batch_idx + 1) % 5 == 0:
            save_checkpoint(checkpoint_path, list(processed_indices), results)
            tqdm.write(f"Checkpoint saved: {len(processed_indices)} samples processed")

    save_checkpoint(checkpoint_path, list(processed_indices), results)
    return results


def save_results(results: list, output_file: Path, config: GenerationConfig):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump({
            "config": asdict(config),
            "total_samples": len(results),
            "results": results
        }, f, indent=2)
    print(f"\nResults saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate TACO/APPS reference decompositions.")

    parser.add_argument("--dataset-path", type=str, default="data/taco/train",
                        help="Path to load_from_disk dataset")
    parser.add_argument("--output-file", type=str, default="artifacts/decompositions.json")

    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-32B-Instruct-AWQ",
                        help="Model to use for decomposition")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)

    parser.add_argument("--no-resume", action="store_true",
                        help="Disable resuming from checkpoint (starts fresh)")
    args = parser.parse_args()

    config = GenerationConfig(
        model_name=args.model,
        batch_size=args.batch_size,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    print("Configuration:")
    print(f"  Model: {config.model_name}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Resume: {not args.no_resume}")

    print(f"\nLoading dataset from: {args.dataset_path}")
    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(
            f"Dataset path does not exist: {args.dataset_path}\n"
            f"Expected a HuggingFace dataset saved with save_to_disk()."
        )

    dataset = load_from_disk(args.dataset_path)
    print(f"Loaded {len(dataset)} samples")

    output_file = Path(args.output_file)
    output_dir = output_file.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    results = generate_decompositions(
        dataset,
        config,
        output_dir,
        resume=not args.no_resume,
    )

    save_results(results, output_file, config)


if __name__ == "__main__":
    main()
