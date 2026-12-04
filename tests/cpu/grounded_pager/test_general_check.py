"""General-ability check: the markers accept right replies and refuse near misses, and the prompt set is fixed."""

import pytest

pytest.importorskip("torch")

from scripts.grounded_pager import general_check  # noqa: E402


def test_case_set_is_forty_prompts_in_four_areas():
    cases = general_check.build_cases()
    assert len(cases) == 40
    assert {case["area"] for case in cases} == {"math", "knowledge", "format", "tool_use"}
    assert len({case["prompt"] for case in cases}) == 40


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


def test_tool_call_needs_the_name_and_arguments():
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    assert general_check.tool_ok(call, "get_weather", {"city": "paris"})
    assert not general_check.tool_ok(call, "get_weather", {"city": "tokyo"})
    assert not general_check.tool_ok(call, "search_flights", {})
    assert not general_check.tool_ok("The weather in Paris is sunny.", "get_weather", {"city": "paris"})
    assert not general_check.tool_ok(call + call, "get_weather", {"city": "paris"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
