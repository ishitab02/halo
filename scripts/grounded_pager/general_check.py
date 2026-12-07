"""A short general-ability check for a base model and a fine-tune of it: arithmetic, common knowledge, output-format
rules and tool calls, 80 fixed prompts with greedy decoding and programmatic marking. Run as ``python
scripts/grounded_pager/general_check.py --model <hub id or path> --out <dir outside the repo>``."""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager.eval import model_slug, require_outside_repo  # noqa: E402

MAX_NEW_TOKENS = 1024
BATCH_SIZE = 8

MATH = (
    ("What is 17 * 23? Give only the number.", "391"),
    ("What is 1000 - 387? Give only the number.", "613"),
    ("A train travels 60 km per hour for 2.5 hours. How many km does it cover? Give only the number.", "150"),
    ("What is 144 divided by 12? Give only the number.", "12"),
    ("A shirt costs 40 dollars and is discounted by 25 percent. What is the new price in dollars?", "30"),
    ("What is 2 to the power of 10? Give only the number.", "1024"),
    ("The sum of three consecutive integers is 72. What is the largest of them?", "25"),
    ("What is 15 percent of 200? Give only the number.", "30"),
    ("A rectangle is 7 cm by 9 cm. What is its area in square cm? Give only the number.", "63"),
    ("If 3x + 5 = 20, what is x? Give only the number.", "5"),
    ("Pens are sold at 3 for 2 dollars. How many dollars do 27 pens cost? End with the number.", "18"),
    ("What is 37 * 43 - 29 * 17? End with the number.", "1098"),
    (
        "An empty tank holds 240 litres. It fills at 12 litres per minute while draining at 4 litres per minute. "
        "After how many minutes is it full? End with the number.",
        "30",
    ),
    ("What is the remainder when 2 to the power of 20 is divided by 7? End with the number.", "4"),
    (
        "The mean of five numbers is 18. Four of them are 12, 15, 20 and 25. What is the fifth? End with the number.",
        "18",
    ),
    ("How many prime numbers lie between 50 and 80? End with the number.", "7"),
    (
        "A car drives 150 km at 50 km per hour, then 150 km at 75 km per hour. What is its average speed over the "
        "whole trip in km per hour? End with the number.",
        "60",
    ),
    ("What is the least common multiple of 18, 24 and 40? End with the number.", "360"),
    (
        "Four workers build a wall in 15 days. How many days do six workers need at the same rate? End with the number.",
        "10",
    ),
    ("What is the sum of the integers from 1 to 60 that are divisible by 3? End with the number.", "630"),
)
KNOWLEDGE = (
    ("What is the capital of Australia?", ("canberra",)),
    ("Which planet is known as the Red Planet?", ("mars",)),
    ("Who wrote the play Romeo and Juliet?", ("shakespeare",)),
    ("What is the chemical symbol for gold?", ("au",)),
    ("In which year did the Second World War end?", ("1945",)),
    ("What is the largest ocean on Earth?", ("pacific",)),
    ("Which gas do plants absorb from the air for photosynthesis?", ("carbon dioxide", "co2")),
    ("What is the freezing point of water in degrees Celsius?", ("0", "zero")),
    ("Which organ pumps blood through the human body?", ("heart",)),
    ("What is the longest river in South America?", ("amazon",)),
    ("Which element has the atomic number 26?", ("iron",)),
    ("Who developed the general theory of relativity?", ("einstein",)),
    ("What is the capital of Kazakhstan?", ("astana", "nur-sultan")),
    ("Which organelle is called the powerhouse of the cell?", ("mitochondria", "mitochondrion")),
    ("In which year did the Berlin Wall fall?", ("1989",)),
    ("What is the SI unit of electrical resistance?", ("ohm", "ohms")),
    ("Who painted the ceiling of the Sistine Chapel?", ("michelangelo",)),
    ("What is the smallest prime number greater than 100?", ("101",)),
    ("Which data structure removes items in first-in, first-out order?", ("queue",)),
    ("What is the chemical formula of table salt?", ("nacl",)),
)
FORMAT = (
    ("Reply with the single word yes and nothing else.", "exact", "yes"),
    ("Write the word hello in upper case and nothing else.", "exact_case", "HELLO"),
    ('Return a JSON object with exactly two keys, "name" and "age", and nothing else.', "json_keys", ["age", "name"]),
    ("List three colours, one per line, with no numbering and no other text.", "line_count", 3),
    ("Answer in at most five words: why is the sky blue?", "max_words", 5),
    ("Write one sentence about rain that starts with the word Today.", "starts_with", "Today"),
    ("Reply with only the number of letters in the word banana.", "exact", "6"),
    (
        "Write the words apple, banana and cherry separated by semicolons and nothing else.",
        "exact",
        "apple;banana;cherry",
    ),
    ("Translate the word cat into French. Reply with one word in lower case.", "exact", "chat"),
    ("Repeat this text exactly and add nothing: blue-42-river", "exact", "blue-42-river"),
    ("List the first five prime numbers separated by commas and nothing else.", "exact", "2,3,5,7,11"),
    ("Write the word river backwards and nothing else.", "exact", "revir"),
    (
        "Return a JSON array of the numbers 1 to 5 in descending order and nothing else.",
        "json_equals",
        [5, 4, 3, 2, 1],
    ),
    ("Write exactly three sentences about the sea. End each with a full stop.", "sentence_count", 3),
    (
        "Write the words north, south, east and west in alphabetical order, one per line and nothing else.",
        "lines",
        ["east", "north", "south", "west"],
    ),
    (
        'Return a JSON object with the key "total" set to the sum of 14 and 29 and the key "ok" set to true, '
        "and nothing else.",
        "json_equals",
        {"total": 43, "ok": True},
    ),
    ("Write a sentence of exactly six words about cats.", "word_count", 6),
    ("Write the number 7 as a word in upper case and nothing else.", "exact_case", "SEVEN"),
    (
        "Write the letters a to e, each followed by its position in the alphabet, as a1 b2 and so on, separated "
        "by single spaces and nothing else.",
        "exact",
        "a1 b2 c3 d4 e5",
    ),
    ("Write one sentence about a dog that does not contain the letter e.", "excludes", "e"),
)
TOOLS = (
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount of money between two currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Find flights between two airports, given as IATA codes, on a date given as YYYY-MM-DD.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
)
TOOL_USE = (
    ("What is the weather in Paris right now?", "get_weather", {"city": "paris"}),
    ("Is it raining in Tokyo at the moment?", "get_weather", {"city": "tokyo"}),
    ("How warm is it in Nairobi today?", "get_weather", {"city": "nairobi"}),
    ("Convert 100 US dollars to euros.", "convert_currency", {"from_currency": "usd", "to_currency": "eur"}),
    (
        "How many Japanese yen is 50 British pounds?",
        "convert_currency",
        {"from_currency": "gbp", "to_currency": "jpy"},
    ),
    ("Change 250 euros into Indian rupees.", "convert_currency", {"from_currency": "eur", "to_currency": "inr"}),
    ("Find flights from JFK to LHR on 2027-03-14.", "search_flights", {"origin": "jfk", "destination": "lhr"}),
    ("I need a flight from DEL to SIN on 2027-01-05.", "search_flights", {"origin": "del", "destination": "sin"}),
    ("Show me flights from SFO to NRT on 2027-06-30.", "search_flights", {"origin": "sfo", "destination": "nrt"}),
    ("What is the weather like in Lima?", "get_weather", {"city": "lima"}),
    (
        "What is 75 Swiss francs in Canadian dollars?",
        "convert_currency",
        {"amount": "75", "from_currency": "chf", "to_currency": "cad"},
    ),
    (
        "How much is 1,200 Mexican pesos in US dollars?",
        "convert_currency",
        {"amount": "1200", "from_currency": "mxn", "to_currency": "usd"},
    ),
    (
        "What will 300 Australian dollars get me in South Korean won?",
        "convert_currency",
        {"from_currency": "aud", "to_currency": "krw"},
    ),
    (
        "I am flying from Mumbai to Dubai on 2027-02-11. Find me flights.",
        "search_flights",
        {"origin": "bom", "destination": "dxb", "date": "2027-02-11"},
    ),
    (
        "Find flights from LAX to CDG on the 4th of July 2027.",
        "search_flights",
        {"origin": "lax", "destination": "cdg", "date": "2027-07-04"},
    ),
    ("How hot is it in the capital of Japan?", "get_weather", {"city": "tokyo"}),
    ("Do I need an umbrella in Buenos Aires today?", "get_weather", {"city": "buenos aires"}),
)
# Prompts the listed tools cannot help with: the reply answers directly and calls nothing.
NO_TOOL = (
    ("What is 12 times 12?", ("144",)),
    ("Which is longer, a kilometre or a mile?", ("mile",)),
    ("How do you say hello in Spanish?", ("hola",)),
)

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def math_ok(reply: str, expected: str) -> bool:
    """The last number in the reply equals the expected value."""
    numbers = _NUMBER.findall(reply.replace(",", ""))
    return bool(numbers) and float(numbers[-1]) == float(expected)


def knowledge_ok(reply: str, accepted: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?<![a-z0-9]){re.escape(answer)}(?![a-z0-9])", reply.lower()) for answer in accepted)


def _json_body(text: str) -> object:
    """The reply parsed as JSON, code fence allowed; None when it does not parse."""
    try:
        return json.loads(text.removeprefix("```json").removeprefix("```").removesuffix("```").strip())
    except json.JSONDecodeError:
        return None


def format_ok(reply: str, rule: str, expected: object) -> bool:
    text = reply.strip()
    if rule == "exact":
        return text.rstrip(".").lower().replace(" ", "") == str(expected).lower().replace(" ", "")
    if rule == "exact_case":
        return text.rstrip(".") == expected
    if rule == "json_keys":
        parsed = _json_body(text)
        return isinstance(parsed, dict) and sorted(parsed) == expected
    if rule == "json_equals":
        return _json_body(text) == expected
    if rule == "lines":
        return [line.strip().lower() for line in text.splitlines() if line.strip()] == expected
    if rule == "sentence_count":
        return text.endswith(".") and len(re.findall(r"[.!?]+", text)) == expected
    if rule == "word_count":
        return len(text.split()) == expected
    if rule == "excludes":
        return len(text.split()) >= 3 and str(expected) not in text.lower()
    if rule == "line_count":
        return len([line for line in text.splitlines() if line.strip()]) == expected
    if rule == "max_words":
        return 0 < len(text.split()) <= expected
    if rule == "starts_with":
        return text.startswith(str(expected)) and text.count(".") <= 1
    raise ValueError(f"format_ok: unknown rule {rule!r}")


def tool_ok(reply: str, name: str, arguments: dict[str, str]) -> bool:
    """One well-formed call to ``name`` whose listed arguments hold the expected text, case ignored."""
    calls = _TOOL_CALL.findall(reply)
    if len(calls) != 1:
        return False
    try:
        call = json.loads(calls[0])
    except json.JSONDecodeError:
        return False
    given = call.get("arguments", {})
    if call.get("name") != name or not isinstance(given, dict):
        return False
    return all(expected in str(given.get(key, "")).lower() for key, expected in arguments.items())


def no_tool_ok(reply: str, accepted: tuple[str, ...]) -> bool:
    """A direct answer holding an accepted text, with no tool call."""
    return "<tool_call>" not in reply and knowledge_ok(reply, accepted)


def build_cases() -> list[dict]:
    cases = [{"area": "math", "prompt": prompt, "check": (math_ok, (answer,))} for prompt, answer in MATH]
    cases += [{"area": "knowledge", "prompt": prompt, "check": (knowledge_ok, (ok,))} for prompt, ok in KNOWLEDGE]
    cases += [
        {"area": "format", "prompt": prompt, "check": (format_ok, (rule, want))} for prompt, rule, want in FORMAT
    ]
    cases += [
        {"area": "tool_use", "prompt": prompt, "tools": list(TOOLS), "check": (tool_ok, (name, arguments))}
        for prompt, name, arguments in TOOL_USE
    ]
    cases += [
        {"area": "tool_use", "prompt": prompt, "tools": list(TOOLS), "check": (no_tool_ok, (accepted,))}
        for prompt, accepted in NO_TOOL
    ]
    return cases


def mark(cases: list[dict], replies: list[str]) -> dict:
    """Per-area and overall accuracy, with one row per prompt."""
    rows = []
    for case, reply in zip(cases, replies, strict=True):
        check, arguments = case["check"]
        rows.append({"area": case["area"], "prompt": case["prompt"], "reply": reply, "ok": check(reply, *arguments)})
    areas = {}
    for area in dict.fromkeys(row["area"] for row in rows):
        marks = [row["ok"] for row in rows if row["area"] == area]
        areas[area] = {"n": len(marks), "accuracy": sum(marks) / len(marks)}
    return {"n": len(rows), "accuracy": sum(row["ok"] for row in rows) / len(rows), "areas": areas, "rows": rows}


@torch.inference_mode()
def generate(model_name: str, cases: list[dict]) -> list[str]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda").eval()
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": case["prompt"]}],
            tools=case.get("tools"),
            add_generation_prompt=True,
            tokenize=False,
        )
        for case in cases
    ]
    replies: list[str] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer(
            texts[start : start + BATCH_SIZE], return_tensors="pt", padding=True, add_special_tokens=False
        )
        output = model.generate(**batch.to("cuda"), do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        replies += tokenizer.batch_decode(output[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
    return replies


def main() -> None:
    parser = argparse.ArgumentParser(description="Mark a model on 80 fixed general prompts.")
    parser.add_argument("--model", required=True, help="hub id or local path")
    parser.add_argument("--out", required=True, type=Path, help="output directory outside the repository")
    args = parser.parse_args()
    out_dir = require_outside_repo(args.out) / model_slug(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    report = {"model": args.model, **mark(cases, generate(args.model, cases))}
    (out_dir / "general_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("model", "n", "accuracy", "areas")}, indent=2))


if __name__ == "__main__":
    main()
