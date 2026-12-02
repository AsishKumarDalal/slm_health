import src.contamination_check as c
import src.efficiency_report as e


def test_dir_size_mb(tmp_path):
    assert e.dir_size_mb(tmp_path / "missing") == 0.0
    (tmp_path / "a.bin").write_bytes(b"x" * (1024 * 1024))
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"y" * (1024 * 1024))
    assert e.dir_size_mb(tmp_path) == 2.0


def test_quantisation_delta_with_missing_runs():
    rows = e.quantisation_delta({
        "int4": {"sets": {"medal_test": {"em": 0.83}},
                 "per_lang": {"en": {"hallucination": 0.02,
                                     "dose_violations": 0}}},
    })
    assert [r["quant"] for r in rows] == ["fp16", "int8", "int4"]
    assert rows[0]["task1_em"] is None
    assert rows[2]["task1_em"] == 0.83
    assert rows[2]["task2_hallucination"] == 0.02


def test_render_markdown_contains_measured_table():
    text = e.render_markdown({
        "machine": {"gpu": "T4", "cpu": "Xeon", "ram_gb": 16, "os": "Linux"},
        "inference_peak_vram_gb": 2.1, "gpu_tokens_per_sec": 42.0,
        "cpu_tokens_per_sec": None, "adapter_size_mb": 40.0,
        "merged_size_mb": 3000.0,
        "quantisation": [{"quant": "fp16", "task1_em": 0.84,
                          "task2_hallucination": 0.01,
                          "task2_dose_violations": 0},
                         {"quant": "int4", "task1_em": 0.83,
                          "task2_hallucination": 0.02,
                          "task2_dose_violations": 1}],
    })
    assert "| GPU | T4 |" in text
    assert "| int4 | 0.83 |" in text
    assert "Not-measured cells are null" in text


def test_machine_identity_keys():
    ident = e.machine_identity()
    assert set(ident) == {"gpu", "cpu", "ram_gb", "os", "python"}
    assert ident["os"]


def test_minhash_and_jaccard_are_deterministic():
    a = "take metformin 500 mg twice daily follow up in two weeks"
    b = "take metformin 500 mg twice daily follow up in two weeks"
    assert c.word_shingles(a) == c.word_shingles(b)
    assert c.minhash_signature(a) == c.minhash_signature(b)
    assert c.jaccard(c.word_shingles(a), c.word_shingles(b)) == 1.0
    assert c.word_shingles("") == set()


def test_duplicate_clusters_groups_near_duplicates():
    base = "take metformin 500 mg twice daily and follow up in two weeks"
    texts = [base, base, "completely unrelated surgical pathology report text"]
    clusters = c.duplicate_clusters(texts, threshold=0.9)
    assert len(clusters) == 1
    assert sorted(clusters[0]) == [0, 1]


def test_exact_overlap_and_near_pairs():
    overlap = c.exact_overlap(["Take it OD.", "Other"], ["take it od", "new"])
    assert overlap["n_overlap"] == 1

    def embed(texts):
        table = {"alpha": [1.0, 0.0], "beta": [1.0, 0.0], "gamma": [0.0, 1.0]}
        return [table[t] for t in texts]

    hits = c.near_duplicate_pairs(["alpha"], ["beta", "gamma"], embed)
    assert len(hits) == 1 and hits[0]["cosine"] == 1.0
    assert c.near_duplicate_pairs(["alpha"], ["beta"], None) == []


def test_render_report_marks_pass():
    payload = {
        "medal_splits": {"kept": True, "exact_overlap": {"n_overlap": 0}},
        "indian_100": {"exact_overlap": {"n_overlap": 0}, "near_duplicates": 0},
        "bench_500": {"exact_overlap": {"n_overlap": 0}},
        "teacher": {"n_overlap": 0},
        "mtsamples": {"clusters": 0, "clustered_docs": 0},
        "embeddings": False,
    }
    text = c.render_report(payload)
    assert text.count("PASS") == 6
    assert "MinHash" in text
