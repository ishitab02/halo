"""Grounded Pager SFT rows: the ``messages`` shape of a trace, the general share, the seeded shuffle, the meta file's
line-for-line provenance, the prompt-size cut and the refusals."""

import json

import pytest

from scripts.grounded_pager import generate, sft_data, task

TEACHER = "stub: teacher-1"
SOURCE = "stub/chat@train"
N_TRACES = 17
N_GENERAL = 3


def completion(item: dict) -> str:
    return f"ROOT_CAUSE: \\boxed{{{item['answer']}}}\nEVIDENCE: {item['gold_evidence'][0]}\nWHY: Line shows it."


def build_traces(n: int = N_TRACES) -> list[dict]:
    fields = ("id", "split", "seed", "generator_version", "fault_family", "topology_hash")
    return [
        {field: item[field] for field in fields}
        | {"teacher": TEACHER, "completion": completion(item), "prompt": item["prompt"]}
        for item in generate.build_items("train", n)
    ]


def build_general(n: int = 10) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "user", "content": f"question {index}"},
                {"role": "assistant", "content": f"reply {index}"},
            ],
            "extra_column": index,
        }
        for index in range(n)
    ]


def build(traces=None, general=None, share=0.15, max_prompt_chars=task.MAX_PROMPT_CHARS, seed=42):
    traces = build_traces() if traces is None else traces
    general = build_general() if general is None else general
    return sft_data.build_sft_pairs(traces, general, SOURCE, share, max_prompt_chars, seed)


def test_trace_rows_are_system_bundle_and_teacher_completion():
    traces = build_traces(3)
    pairs, counts = sft_data.build_sft_pairs(traces, [], None, 0.15, task.MAX_PROMPT_CHARS, 42)
    assert counts["task_rows_written"] == 3 and counts["general_rows_written"] == 0
    by_id = {trace["id"]: trace for trace in traces}
    assert sorted(meta["id"] for _, meta in pairs) == sorted(by_id)
    for row, meta in pairs:
        trace = by_id[meta["id"]]
        assert list(row) == ["messages"]
        assert [message["role"] for message in row["messages"]] == ["system", "user", "assistant"]
        assert row["messages"][0]["content"] == task.SYSTEM_PROMPT
        assert row["messages"][:2] == trace["prompt"] and row["messages"][2]["content"] == trace["completion"]


def test_general_rows_form_the_requested_share():
    pairs, counts = build()
    kinds = [meta["source"] for _, meta in pairs]
    assert kinds.count(SOURCE) == N_GENERAL and kinds.count(sft_data.TRACE_SOURCE) == N_TRACES
    assert kinds.count(SOURCE) / len(pairs) == pytest.approx(0.15)
    assert counts == {
        "task_rows_read": N_TRACES,
        "task_rows_over_prompt_chars": 0,
        "task_rows_written": N_TRACES,
        "general_rows_read": 10,
        "general_rows_over_prompt_chars": 0,
        "general_rows_written": N_GENERAL,
    }
    half, _ = build(traces=build_traces(4), share=0.5)
    assert [meta["source"] for _, meta in half].count(SOURCE) == 4
    none, _ = build(share=0.0)
    assert len(none) == N_TRACES


def test_meta_lines_describe_the_row_on_the_same_line():
    traces, general = build_traces(), build_general()
    pairs, _ = build(traces, general)
    by_id = {trace["id"]: trace for trace in traces}
    indices = []
    for row, meta in pairs:
        if meta["source"] == SOURCE:
            assert set(meta) == {"source", "row_index"}
            assert row == {"messages": general[meta["row_index"]]["messages"]}
            indices.append(meta["row_index"])
        else:
            trace = by_id[meta["id"]]
            assert meta == {key: value for key, value in trace.items() if key not in ("prompt", "completion")} | {
                "source": sft_data.TRACE_SOURCE
            }
            assert row["messages"][1] == generate.build_item("train", meta["seed"])["prompt"][1]
    assert len(set(indices)) == N_GENERAL


def test_the_seed_fixes_the_draw_and_the_order():
    again = build(seed=42)
    assert build(seed=42) == again
    other, _ = build(seed=43)
    assert [meta for _, meta in other] != [meta for _, meta in again[0]]
    assert sorted(meta.get("id", "") for _, meta in other) == sorted(meta.get("id", "") for _, meta in again[0])
    unshuffled = [trace["id"] for trace in build_traces()]
    assert [meta["id"] for _, meta in again[0] if "id" in meta] != unshuffled


def test_rows_over_the_prompt_size_are_dropped_before_the_share():
    traces, general = build_traces(), build_general()
    sizes = sorted(sum(len(message["content"]) for message in trace["prompt"]) for trace in traces)
    general[0]["messages"][0]["content"] = "x" * (sizes[-1] + 1)
    pairs, counts = build(traces, general, max_prompt_chars=sizes[-2])
    dropped = sum(size > sizes[-2] for size in sizes)
    assert counts["task_rows_over_prompt_chars"] == dropped and counts["task_rows_written"] == N_TRACES - dropped
    assert counts["general_rows_over_prompt_chars"] == 1
    assert all(meta.get("row_index") != 0 for _, meta in pairs)
    for row, _ in pairs:
        assert sum(len(message["content"]) for message in row["messages"][:-1]) <= sizes[-2]
    with pytest.raises(ValueError, match="no task row"):
        build(traces, general, max_prompt_chars=10)


def test_too_few_general_rows_are_refused():
    with pytest.raises(ValueError, match="takes 3 general rows, but only 2"):
        build(general=build_general(2))
    with pytest.raises(ValueError, match="general_share"):
        build(share=1.0)


def test_malformed_inputs_are_refused():
    traces = build_traces(3)
    with pytest.raises(ValueError, match="repeat an item id"):
        build(traces=[*traces, traces[0]])
    with pytest.raises(ValueError, match="'train'"):
        build(traces=[traces[0] | {"split": "val"}])
    with pytest.raises(ValueError, match="SYSTEM_PROMPT"):
        build(traces=[traces[0] | {"prompt": traces[0]["prompt"][1:]}])
    with pytest.raises(ValueError, match="blank"):
        build(traces=[traces[0] | {"completion": " "}])
    with pytest.raises(ValueError, match="row 1"):
        build(general=[*build_general(1), {"messages": [{"role": "user", "content": "question"}]}])
    with pytest.raises(ValueError, match="row 0"):
        build(general=[{"text": "no messages"}])


def test_cli_writes_rows_and_meta_line_for_line(tmp_path, capsys):
    traces_path, general_path = tmp_path / "traces.jsonl", tmp_path / "general.jsonl"
    traces_path.write_text("".join(json.dumps(trace) + "\n" for trace in build_traces()))
    general_path.write_text("".join(json.dumps(row) + "\n" for row in build_general()))
    out, meta_out = tmp_path / "data" / "train_sft.jsonl", tmp_path / "data" / "train_sft_meta.jsonl"
    argv = ["--traces", str(traces_path), "--out", str(out), "--meta_out", str(meta_out)]
    sft_data.main([*argv, "--general", str(general_path), "--general_source", SOURCE])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    metas = [json.loads(line) for line in meta_out.read_text().splitlines()]
    expected, _ = build()
    assert rows == [row for row, _ in expected] and metas == [meta for _, meta in expected]
    assert f"wrote {N_TRACES + N_GENERAL} rows" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        sft_data.main([*argv, "--general", str(general_path)])
    sft_data.main(argv)
    assert len(out.read_text().splitlines()) == N_TRACES


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
