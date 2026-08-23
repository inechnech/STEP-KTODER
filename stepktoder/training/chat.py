from __future__ import annotations

from typing import Dict, List, Tuple


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that writes correct and efficient Python code. "
    "Return only the code unless the user explicitly asks for explanation."
)


def apply_chat_template(
    tokenizer,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool,
) -> List[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=True)

    parts: List[str] = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        parts.append(f"[{role.upper()}]\n{content}\n")
    if add_generation_prompt:
        parts.append("[ASSISTANT]\n")
    return tokenizer.encode("\n".join(parts))


def build_full_and_prompt_ids(
    tokenizer,
    prompt: str,
    answer: str,
    system_prompt: str,
) -> Tuple[List[int], List[int]]:
    prompt_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    prompt_ids = apply_chat_template(tokenizer, prompt_messages, add_generation_prompt=True)

    full_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    full_ids = apply_chat_template(tokenizer, full_messages, add_generation_prompt=False)

    if len(full_ids) >= len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        return full_ids, prompt_ids

    answer_ids = tokenizer(answer, add_special_tokens=False).get("input_ids", [])
    if answer_ids and full_ids[-len(answer_ids) :] == answer_ids:
        return full_ids, full_ids[: -len(answer_ids)]

    return full_ids, prompt_ids
