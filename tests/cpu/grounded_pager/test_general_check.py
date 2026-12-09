"""General-ability check: pure-Python markers accept right replies and refuse near misses and tool-format drift,
and the 80-prompt suite stays fixed."""

from collections import Counter

import pytest

from scripts.grounded_pager import general_check


def _wrap_call(name: str, arguments: dict) -> str:
    return f"<tool_call>\n{general_check.json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def test_case_set_is_eighty_prompts_in_four_areas():
    cases = general_check.build_cases()
    assert len({case["prompt"] for case in cases}) == 80
    assert Counter(case["area"] for case in cases) == {"math": 20, "knowledge": 20, "format": 20, "tool_use": 20}
    for prompt, name, expected in general_check.TOOL_USE:
        required = set(general_check.TOOL_SCHEMAS[name]["required"])
        assert required <= set(expected), f"{prompt!r} omits required args {required - set(expected)}"


def test_math_reads_the_last_number():
    assert general_check.math_ok("17 * 23 = 391", "391")
    assert general_check.math_ok("The price is 30.0 dollars.", "30")
    assert not general_check.math_ok("391 is wrong, it is 390", "391")
    assert not general_check.math_ok("no number here", "391")


def test_knowledge_matches_whole_words():
    assert general_check.knowledge_ok("It is Canberra.", ("canberra",))
    assert not general_check.knowledge_ok("Australia", ("au",))


def test_format_rules():
    assert general_check.format_ok("Yes.", "exact", "yes")
    assert not general_check.format_ok("Yes, of course", "exact", "yes")
    assert not general_check.format_ok("hello", "exact_case", "HELLO")
    assert general_check.format_ok('{"name": "Ann", "age": 3}', "json_keys", ["age", "name"])
    assert not general_check.format_ok('{"name": "Ann"}', "json_keys", ["age", "name"])
    assert general_check.format_ok("red\nblue\ngreen", "line_count", 3)
    assert not general_check.format_ok("one two three four five six", "max_words", 5)
    assert general_check.format_ok("```json\n[5, 4, 3, 2, 1]\n```", "json_equals", [5, 4, 3, 2, 1])
    assert not general_check.format_ok("[1, 2, 3, 4, 5]", "json_equals", [5, 4, 3, 2, 1])
    assert general_check.format_ok("East\nNorth\nSouth\nWest", "lines", ["east", "north", "south", "west"])
    assert not general_check.format_ok("north\nsouth\neast\nwest", "lines", ["east", "north", "south", "west"])
    assert general_check.format_ok("It is wide. It is deep. It is cold.", "sentence_count", 3)
    assert not general_check.format_ok("It is wide. It is deep.", "sentence_count", 3)
    assert general_check.format_ok("Cats sleep through most warm afternoons.", "word_count", 6)
    assert not general_check.format_ok("Cats sleep.", "word_count", 6)
    assert general_check.format_ok("A dog ran to its ball.", "excludes", "e")
    assert not general_check.format_ok("The dog ran.", "excludes", "e")


def test_tool_call_needs_the_name_and_arguments():
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    assert general_check.tool_ok(call, "get_weather", {"city": "paris"})
    assert general_check.tool_ok(
        _wrap_call("get_weather", {"city": "Paris, France"}), "get_weather", {"city": "paris"}
    )
    assert not general_check.tool_ok(call, "get_weather", {"city": "tokyo"})
    assert not general_check.tool_ok(call, "search_flights", {})
    assert not general_check.tool_ok("The weather in Paris is sunny.", "get_weather", {"city": "paris"})
    assert not general_check.tool_ok(call + call, "get_weather", {"city": "paris"})


def test_tool_call_rejects_format_and_schema_drift():
    valid_fx = _wrap_call("convert_currency", {"amount": 75, "from_currency": "CHF", "to_currency": "CAD"})
    assert general_check.tool_ok(
        valid_fx, "convert_currency", {"amount": 75, "from_currency": "chf", "to_currency": "cad"}
    )
    # Numeric exactness & JSON type check (not substring "75" in 750, and not string "75").
    assert not general_check.tool_ok(
        _wrap_call("convert_currency", {"amount": 750, "from_currency": "CHF", "to_currency": "CAD"}),
        "convert_currency",
        {"amount": 75, "from_currency": "chf", "to_currency": "cad"},
    )
    assert not general_check.tool_ok(
        _wrap_call("convert_currency", {"amount": "75", "from_currency": "CHF", "to_currency": "CAD"}),
        "convert_currency",
        {"amount": 75, "from_currency": "chf", "to_currency": "cad"},
    )
    # Exact IATA code / date check (not substring "usd" in "usdt").
    assert not general_check.tool_ok(
        _wrap_call("convert_currency", {"amount": 100, "from_currency": "USDT", "to_currency": "EUR"}),
        "convert_currency",
        {"amount": 100, "from_currency": "usd", "to_currency": "eur"},
    )
    assert not general_check.tool_ok(
        _wrap_call("search_flights", {"origin": "JFK", "destination": "LHR", "date": "2027-03-15"}),
        "search_flights",
        {"origin": "jfk", "destination": "lhr", "date": "2027-03-14"},
    )
    # Missing required, unknown argument, extra top-level key, trailing text, hallucinated response, broken prefix tag.
    assert not general_check.tool_ok(
        _wrap_call("convert_currency", {"from_currency": "USD", "to_currency": "EUR"}),
        "convert_currency",
        {"from_currency": "usd", "to_currency": "eur"},
    )
    assert not general_check.tool_ok(
        _wrap_call("get_weather", {"city": "Paris", "unit": "celsius"}),
        "get_weather",
        {"city": "paris"},
    )
    assert not general_check.tool_ok(
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}, "id": "1"}\n</tool_call>',
        "get_weather",
        {"city": "paris"},
    )
    assert not general_check.tool_ok(
        _wrap_call("get_weather", {"city": "Paris"}) + "\nROOT_CAUSE: drift",
        "get_weather",
        {"city": "paris"},
    )
    assert not general_check.tool_ok(
        _wrap_call("get_weather", {"city": "Paris"}) + "\n<tool_response>{}</tool_response>",
        "get_weather",
        {"city": "paris"},
    )
    assert not general_check.tool_ok(
        "<tool_call>broken</tool_call>" + _wrap_call("get_weather", {"city": "Paris"}),
        "get_weather",
        {"city": "paris"},
    )


def test_a_direct_answer_must_not_call_a_tool():
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    assert general_check.no_tool_ok("12 times 12 is 144.", ("144",))
    assert not general_check.no_tool_ok("144 " + call, ("144",))
    assert not general_check.no_tool_ok("144 </tool_call>", ("144",))
    assert not general_check.no_tool_ok('{"name": "get_weather", "arguments": {"city": "Paris"}} 144', ("144",))
    assert not general_check.no_tool_ok("It is 142.", ("144",))


def test_mark_reports_area_accuracy_and_tool_format_drift():
    cases = general_check.build_cases()
    replies = []
    for case in cases:
        check, args = case["check"]
        if check is general_check.math_ok:
            replies.append(args[0] if case["prompt"] != general_check.MATH[0][0] else "<tool_call>oops</tool_call>")
        elif check is general_check.knowledge_ok:
            replies.append(args[0][0])
        elif check is general_check.format_ok:
            rule, want = args
            if rule in ("exact", "exact_case"):
                replies.append(str(want))
            elif rule == "json_keys":
                replies.append('{"name": "Ann", "age": 3}')
            elif rule == "json_equals":
                replies.append(general_check.json.dumps(want))
            elif rule == "line_count":
                replies.append("a\nb\nc")
            elif rule == "max_words":
                replies.append("short answer")
            elif rule == "starts_with":
                replies.append(f"{want} is wet.")
            elif rule == "sentence_count":
                replies.append("One. Two. Three.")
            elif rule == "lines":
                replies.append("\n".join(want))
            elif rule == "word_count":
                replies.append("one two three four five six")
            elif rule == "excludes":
                replies.append("a big dog ran")
        elif check is general_check.tool_ok:
            name, expected = args
            if case["prompt"] == general_check.TOOL_USE[0][0]:
                replies.append("<tool_call>not json</tool_call>")
            else:
                replies.append(_wrap_call(name, expected))
        else:
            replies.append(args[0][0])

    report = general_check.mark(cases, replies)
    assert report["n"] == 80
    assert report["areas"]["math"]["accuracy"] == 19 / 20
    assert report["areas"]["knowledge"]["accuracy"] == 1.0
    assert report["areas"]["format"]["accuracy"] == 1.0
    assert report["areas"]["tool_use"]["accuracy"] == 19 / 20
    assert report["tool_format"]["tool_call_prompts"] == 17
    assert report["tool_format"]["tool_call_format_ok"] == 16 / 17
    assert report["tool_format"]["no_tool_prompts"] == 3
    assert report["tool_format"]["no_tool_abstention_ok"] == 1.0
    assert report["tool_format"]["overall_tool_format_ok"] == 19 / 20
    assert report["tool_format"]["non_tool_spurious_tool_calls"] == 1
    assert report["tool_format"]["error_counts"] == {"invalid_json": 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
