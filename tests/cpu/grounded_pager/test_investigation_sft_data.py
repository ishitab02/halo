"""Investigation SFT rows: teacher rows kept whole beside general rows in one file, the general share, the seeded
shuffle, the scanner drop and the refusals."""

import pytest

from scripts.grounded_pager import investigation_rows, investigation_sft_data, task

TEACHER = "stub: teacher-1"
SOURCE = "stub/chat@train"
FIRST = task.SPLITS["train"].first_seed
N_TEACHER = 17
N_GENERAL = 3
TOOLS = [{"type": "function", "function": {"name": "read_logs", "parameters": {"type": "object"}}}]


def teacher_row(seed: int) -> dict:
    row = investigation_rows.build_row("train", seed, teacher=TEACHER, include_bundle=False)
    opening = row.pop("prompt")
    call = {"id": "c0", "type": "function", "function": {"name": "read_logs", "arguments": '{"service": "a"}'}}
    messages = [
        {"role": "system", "content": "Investigate the incident."},
        {"role": "user", "content": str(opening)},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "L001 pool exhausted", "tool_call_id": "c0", "name": "read_logs"},
        {"role": "assistant", "content": f"ROOT_CAUSE: \\boxed{{{row['answer']}}}\nEVIDENCE: L001"},
    ]
    return {**row, "id": f"{row['id']}-s0", "messages": messages, "tools": TOOLS, "sampling_seed": 0}


def teacher_rows(n: int = N_TEACHER) -> list[dict]:
    return [teacher_row(seed) for seed in range(FIRST, FIRST + n)]


def general_rows(n: int = 10) -> list[dict]:
    return [
        {
            "id": f"chat-{index}",
            "messages": [
                {"role": "user", "content": f"question {index}"},
                {"role": "assistant", "content": f"reply {index}"},
            ],
        }
        for index in range(n)
    ]


def build(teacher=None, general=None, share=0.15, max_prompt_chars=10**6, seed=42):
    teacher = teacher_rows() if teacher is None else teacher
    general = general_rows() if general is None else general
    return investigation_sft_data.build_mixed_pairs(teacher, general, SOURCE, share, max_prompt_chars, seed)


def test_teacher_rows_stay_whole_and_general_rows_fill_the_share():
    teacher = teacher_rows()
    pairs, counts = build(teacher=teacher)
    assert counts["task_rows_written"] == N_TEACHER and counts["general_rows_written"] == N_GENERAL
    assert len(pairs) == N_TEACHER + N_GENERAL
    by_id = {row["id"]: row for row in teacher}
    kept_teacher = [(row, meta) for row, meta in pairs if meta["source"] == investigation_sft_data.TEACHER_SOURCE]
    assert sorted(row["id"] for row, _ in kept_teacher) == sorted(by_id)
    for row, meta in kept_teacher:
        assert row == by_id[row["id"]]
        assert meta["id"] == row["id"] and meta["teacher"] == TEACHER and meta["sampling_seed"] == 0
    general = [row for row, meta in pairs if meta["source"] == SOURCE]
    assert all(list(row) == ["id", "source", "messages"] and row["source"] == SOURCE for row in general)
    assert {row["id"] for row in general} <= {row["id"] for row in general_rows()}


def test_the_mix_is_fixed_by_the_seed():
    first = [row["id"] for row, _ in build(seed=7)[0]]
    assert first == [row["id"] for row, _ in build(seed=7)[0]]
    assert first != [row["id"] for row, _ in build(seed=8)[0]]


def test_rows_the_scanner_flags_are_dropped(monkeypatch):
    teacher, general = teacher_rows(), general_rows()
    flagged = {teacher[2]["id"], general[0]["id"]}
    monkeypatch.setattr(
        investigation_sft_data.injection_scan,
        "scan_row",
        lambda row: [{"id": row["id"]}] if row["id"] in flagged else [],
    )
    pairs, counts = build(teacher=teacher, general=general)
    assert counts["task_rows_flagged"] == 1 and counts["general_rows_flagged"] == 1
    assert counts["task_rows_written"] == N_TEACHER - 1
    assert not flagged & {row["id"] for row, _ in pairs}


def test_a_repeated_teacher_row_is_refused():
    teacher = teacher_rows(3)
    with pytest.raises(ValueError, match="repeat an id"):
        build(teacher=[*teacher, teacher[0]])


def test_one_trace_per_incident_keeps_the_first_file_s_trace():
    first = teacher_rows(3)
    scripted = [{**row, "id": row["id"].removesuffix("-s0"), "teacher": "script: stub"} for row in teacher_rows(5)]
    pairs, counts = investigation_sft_data.build_mixed_pairs(
        [*first, *scripted], [], SOURCE, 0.0, 10**6, 42, one_trace_per_incident=True
    )
    assert counts["task_rows_same_incident_dropped"] == 3
    by_seed = {row["seed"]: row["teacher"] for row, _ in pairs}
    assert by_seed == {
        FIRST: TEACHER,
        FIRST + 1: TEACHER,
        FIRST + 2: TEACHER,
        FIRST + 3: "script: stub",
        FIRST + 4: "script: stub",
    }


def test_without_the_flag_every_trace_of_an_incident_is_kept():
    first = teacher_rows(2)
    scripted = [{**row, "id": row["id"].removesuffix("-s0")} for row in first]
    pairs, counts = build(teacher=[*first, *scripted], general=[], share=0.0)
    assert counts["task_rows_same_incident_dropped"] == 0 and len(pairs) == 4


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"split": "test"}, "expected an incident of"),
        ({"tools": []}, "'tools' column is missing or empty"),
        ({"messages": [{"role": "user", "content": "only a question"}]}, "ends without the teacher's reply"),
    ],
)
def test_a_malformed_teacher_row_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        build(teacher=[{**teacher_row(FIRST), **change}])


def test_a_general_row_without_an_id_is_refused():
    with pytest.raises(ValueError, match="carries no id"):
        build(general=[{"messages": general_rows(1)[0]["messages"]}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
