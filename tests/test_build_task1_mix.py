import json

import src.build_task1_mix as m


def _chat(context, abbr, gold, id_="x"):
    return {
        "id": id_, "abbr": abbr, "gold": gold,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"Sentence: {context}\nAbbreviation: {abbr}\nExpansion:"},
            {"role": "assistant", "content": gold},
        ],
    }


def test_row_context_chat_and_flat():
    assert m.row_context(_chat("take it daily", "OD", "once daily")) == "take it daily"
    assert m.row_context({"input": "flat context", "abbr": "OD"}) == "flat context"
    assert m.row_context({"context": "direct context"}) == "direct context"


def test_upweight_rows_reaches_target_with_unique_ids():
    extra = [{"id": "a"}, {"id": "b"}]
    rows = m.upweight_rows(extra, 5, seed=42)
    assert len(rows) == 5
    assert len({r["id"] for r in rows}) == 5
    assert all(r["upweighted"] for r in rows)


def test_merge_mix_share_and_determinism():
    medal = [{"id": f"m{i}", "src": "medal"} for i in range(100)]
    c1 = [{"id": f"c1_{i}", "src": "task2_glossary"} for i in range(5)]
    c2 = [{"id": f"c2_{i}", "src": "c2_reference"} for i in range(5)]
    c3 = [{"id": f"c3_{i}", "src": "c3_authored"} for i in range(5)]
    rows1, stats = m.merge_mix(medal, c1, c2, c3, seed=42, shorthand_share=0.18)
    rows2, _ = m.merge_mix(medal, c1, c2, c3, seed=42, shorthand_share=0.18)
    assert [r["id"] for r in rows1] == [r["id"] for r in rows2]
    assert 0.15 <= stats["actual_share"] <= 0.21
    assert stats["total"] == len(rows1)
    assert stats["base"] == 100


def test_merge_mix_without_base():
    rows, stats = m.merge_mix([], [{"id": "c1"}], [], [], seed=42)
    assert stats["base"] == 0 and len(rows) == 1


def test_blocking_exact_dedup():
    test_items = [{"input": "Take it once daily.", "abbr": "OD"}]
    rows = [
        _chat("Take it once daily.", "OD", "once daily", "dup"),
        _chat("Take it twice a day.", "BD", "twice a day", "ok"),
    ]
    kept, dropped = m.blocking_filter(rows, test_items, embed_fn=None)
    assert [r["id"] for r in kept] == ["ok"]
    assert dropped[0]["reason"] == "exact"


def test_blocking_embedding_threshold():
    test_items = [{"input": "alpha beta", "abbr": "A"}]
    rows = [_chat("alpha beta gamma", "A", "x", "near"),
            _chat("totally different", "B", "y", "far")]

    def embed(texts):
        vecs = []
        for t in texts:
            if "alpha" in t:
                vecs.append([1.0, 0.0])
            elif "different" in t:
                vecs.append([0.0, 1.0])
            else:
                vecs.append([0.0, 0.0])
        return vecs

    kept, dropped = m.blocking_filter(rows, test_items, threshold=0.9, embed_fn=embed)
    assert [r["id"] for r in kept] == ["far"]
    assert dropped[0]["reason"] == "near"


def test_generate_c2_cache_and_validation(tmp_path):
    seeds = [{"abbr": "OD", "gold": "once daily"}]
    good = json.dumps({"context": "Tab metformin 500 mg OD after food.",
                       "abbr": "OD", "gold": "once daily"})
    leak = json.dumps({"context": "Use once daily dosing.", "abbr": "OD",
                       "gold": "once daily"})
    calls = []

    def teacher(prompts):
        calls.append(prompts)
        return [good + "\n" + leak + "\nnot json"]

    res = m.generate_c2(seeds, teacher, tmp_path, n_examples=2)
    assert res["stats"]["generated"] == 1
    assert res["stats"]["rejected"] >= 1
    assert (tmp_path / "od.jsonl").exists()
    row = res["rows"][0]
    assert row["abbr"] == "OD" and row["gold"] == "once daily"
    assert "once daily" not in row["input"].lower()

    # second run must reuse the cache and not call the teacher
    def boom(prompts):
        raise AssertionError("teacher must not be called when cached")

    res2 = m.generate_c2(seeds, boom, tmp_path, n_examples=2)
    assert res2["stats"]["cached"] == 1
    assert len(res2["rows"]) == 1


def test_generate_c2_audit_sample(tmp_path):
    seeds = [{"abbr": "OD", "gold": "once daily"}]

    def teacher(prompts):
        lines = []
        for i in range(12):
            lines.append(json.dumps({"context": f"Note {i}: metformin 500 mg OD.",
                                     "abbr": "OD", "gold": "once daily"}))
        return ["\n".join(lines)]

    res = m.generate_c2(seeds, teacher, tmp_path, n_examples=12)
    assert len(res["audit"]) == 1  # every 10th accepted row
    assert res["audit"][0]["correct"] is None


def test_ensure_chat_converts_flat_c1_rows():
    flat = {"id": "c1_x", "input": "Take it OD.", "abbr": "OD", "gold": "once daily"}
    chat = m.ensure_chat(flat)
    assert chat["messages"][-1] == {"role": "assistant", "content": "once daily"}
    assert "Sentence: Take it OD." in chat["messages"][1]["content"]
    already = _chat("x", "OD", "once daily")
    assert m.ensure_chat(already) == already
