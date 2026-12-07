"""General-ability check: the markers accept right replies and refuse near misses, and the prompt set is fixed."""

from collections import Counter

import pytest

pytest.importorskip("torch")

from scripts.grounded_pager import general_check  # noqa: E402


def test_case_set_is_eighty_prompts_in_four_areas():
    cases = general_check.build_cases()
    assert len({case["prompt"] for case in cases}) == 80
    assert Counter(case["area"] for case in cases) == {"math": 20, "knowledge": 20, "format": 20, "tool_use": 20}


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
    assert not general_check.tool_ok(call, "get_weather", {"city": "tokyo"})
    assert not general_check.tool_ok(call, "search_flights", {})
    assert not general_check.tool_ok("The weather in Paris is sunny.", "get_weather", {"city": "paris"})
    assert not general_check.tool_ok(call + call, "get_weather", {"city": "paris"})


def test_a_direct_answer_must_not_call_a_tool():
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    assert general_check.no_tool_ok("12 times 12 is 144.", ("144",))
    assert not general_check.no_tool_ok("144 " + call, ("144",))
    assert not general_check.no_tool_ok("It is 142.", ("144",))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
