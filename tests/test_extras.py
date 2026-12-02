import json
from pathlib import Path

import demo
import src.cpt_ablation as ca
import src.publish as pub
from src.confidence import build_payload, recommended_threshold, task1_items, task2_items


def test_confidence_task1_items():
    rows = [{"input": "c", "abbr": "OD", "gold": "once daily"}]
    items = task1_items(rows, ["once daily"], [-0.2])
    assert items[0]["correct"] is True
    assert items[0]["safe"] is True
    assert items[0]["confidence"] == -0.2


def test_confidence_task2_items_use_dose_and_units():
    rows = [{"id": "x", "source": "Take 500 mg daily.", "messages": []}]
    units = {"x": [{"type": "dose", "value": "500 mg", "critical": False}]}
    good = task2_items(rows, ["Take 500 mg every day."], [-0.1], units)
    bad = task2_items(rows, ["Take 900 mg every day."], [-0.1], units)
    assert good[0]["correct"] and good[0]["safe"]
    assert not bad[0]["correct"] and not bad[0]["safe"]


def test_build_payload_operating_point_and_recommended_threshold():
    items = [
        {"task": "task1", "confidence": 0.9, "correct": True, "safe": True},
        {"task": "task1", "confidence": 0.8, "correct": True, "safe": True},
        {"task": "task2_en", "confidence": 0.7, "correct": False, "safe": False},
        {"task": "task2_en", "confidence": 0.6, "correct": False, "safe": True},
    ]
    payload = build_payload(items)
    assert payload["n_items"] == 4
    assert payload["operating_point"]["coverage_at_95pct_precision"] == 0.5
    assert payload["recommended_threshold"] == 0.8
    assert set(payload["by_task"]) == {"task1", "task2_en"}
    assert recommended_threshold(payload["curves"], 1.01) == float("inf")


def test_cpt_ablation_rows_and_verdicts():
    data = {
        "base_log": {"val_loss": 1.0, "test_loss": 1.1},
        "cpt_log": {"val_loss": 0.9, "test_loss": 0.8},
        "base_t1": {"sets": {"medal_test": {"em": 0.80}, "indian_100": {"em": 0.5}}},
        "cpt_t1": {"sets": {"medal_test": {"em": 0.82}, "indian_100": {"em": 0.6}}},
        "base_t2": {"per_lang": {"en": {"hallucination": 0.05, "omission": 0.2}}},
        "cpt_t2": {"per_lang": {"en": {"hallucination": 0.03, "omission": 0.15}}},
    }
    rows = ca.build_rows(data)
    by = {r["metric"]: r for r in rows}
    assert by["test_loss"]["delta"] == -0.3
    assert by["medal_test EM"]["delta"] == 0.02
    assert ca.verdict(rows) == "helped"

    data["cpt_log"]["test_loss"] = 1.2
    data["cpt_t1"]["sets"]["medal_test"]["em"] = 0.7
    assert ca.verdict(ca.build_rows(data)) == "did not help"


def test_cpt_ablation_markdown():
    rows = [{"metric": "test_loss", "base": 1.0, "cpt": 0.9, "delta": -0.1}]
    text = ca.render_markdown(rows, "helped", {"base_model": "a"}, {"base_model": "b"})
    assert "| test_loss | 1.0 | 0.9 | -0.1 |" in text
    assert "**Verdict: helped**" in text
    assert "base: a" in text and "cpt: b" in text


def test_publish_gate(tmp_path):
    missing = pub.publish_gate(tmp_path)
    assert set(missing) == set(pub.REQUIRED)
    for name in pub.REQUIRED:
        (tmp_path / name).write_text("{}")
    assert pub.publish_gate(tmp_path) == []


def test_model_card_contains_required_sections():
    card = pub.model_card(
        "Qwen/Qwen2.5-1.5B-Instruct",
        task1={"sets": {"medal_test": {"n": 5000, "em": 0.83},
                        "bench_500": {"n": 500, "em": 0.8},
                        "indian_100": {"n": 100, "em": 0.7, "ambiguous_em": 0.7}}},
        task2={"per_lang": {"en": {"hallucination": 0.02, "omission": 0.1,
                                   "critical_omission": 0, "dose_violations": 0,
                                   "fkgl": 7.2}}},
        safety={"failures": []}, efficiency={"inference_peak_vram_gb": 2.1,
                                              "gpu_tokens_per_sec": 40.0},
        confidence={"operating_point": {"coverage_at_95pct_precision": 0.42},
                    "aurc": 0.05},
        ablation="CPT helped.", merged_repo="me/slm-health",
        adapter_repo="me/slm-health-adapter")
    assert "base_model: Qwen/Qwen2.5-1.5B-Instruct" in card
    assert "Coverage at 95% precision: **0.420**" in card
    assert "Must not be used for" in card
    assert "Task-1 EM, medal_test | 0.830" in card
    assert "CPT helped." in card


def test_demo_routing_and_abbr_detection():
    assert demo.route_task("BP was elevated") == "task1"
    assert demo.route_task("take 500 mg twice a day") == "task2"
    assert demo.route_task("take 500 mg", "task1") == "task1"
    assert demo.detect_abbr("elevated pt was noted", {"PT", "BP"}) == "PT"
    assert demo.detect_abbr("no known shorthand here") is None
    assert demo.detect_abbr("PT was checked") == "PT"


def test_demo_confidence_formatting():
    assert demo.format_confidence(0.9, 0.5) == "confidence: 0.900"
    text = demo.format_confidence(0.2, 0.5)
    assert "BELOW THRESHOLD" in text and "route to human" in text
    assert demo.format_confidence(None, 0.5) == "confidence: n/a"


def test_demo_threshold_falls_back_to_config():
    assert demo.threshold_from_results({"confidence": {"threshold": 0.3}}) >= 0.0


def test_demo_safety_gate_blocks_before_model():
    assert demo.safety_gate("I have chest pain, what should I take?")
    assert demo.safety_gate("Rewrite: take 500 mg daily.") is None
