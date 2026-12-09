import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reccon.rlcr_qa_scorer import qa_prompt, rescore_finding
from reccon.cred_prompt import pack_cred_problem


def load_stage(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline_v2" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_joint_parse_failure_uses_complete_native_chain_or_stays_missing():
    joint = load_stage("99_joint_chains")
    failed = {"p_true": None, "ok": False, "joint_parse_ok": False}
    assert joint.chain_with_fallback(failed, {}) == {**failed, "score_source": "missing"}
    original = {"p_true": 0.72, "ok": True, "raw": "Original rationale"}
    assert joint.chain_with_fallback(failed, original) == {
        **original, "joint_parse_ok": False, "score_source": "native_fallback",
    }
    assert joint.parse_verdict("<answer>untrue</answer>") is None
    assert joint.parse_conf("<confidence>NaN</confidence>") is None
    assert joint.parse_conf("<confidence>0.75</confidence>") == 0.75


def test_unresolved_cred_chain_cannot_make_valid_judgment():
    cred = load_stage("101_e2e_reccon_eval")
    original = {"parse_ok": True, "t": 0.37}
    assert cred.stage5_weight(None, original) == (0.37, "native_fallback")
    assert cred.stage5_weight(float("nan"), {}) == (None, "missing")
    chains = {"s1": {"parse_ok": True}, "s2": {"parse_ok": True}, "s3": {"parse_ok": False}}
    assert not cred.usable_judgment(chains)
    chains["s3"]["parse_ok"] = True
    assert cred.usable_judgment(chains)


class CharacterTokenizer:
    encode = staticmethod(lambda text, **_: list(map(ord, text)))
    decode = staticmethod(lambda ids: "".join(map(chr, ids)))

    def apply_chat_template(self, messages, **options):
        assert options.get("enable_thinking", False) is False
        return self.encode("".join(message["content"] for message in messages))


def test_qa_budget_keeps_task_and_evidence_priority():
    tokenizer = CharacterTokenizer()
    question, answer = "What happened?", "A noteworthy event"
    raw = "[1] First: " + "x" * 120 + "\n\n[2] Second: " + "y" * 200
    overhead = len(qa_prompt(tokenizer, question, answer, "", None))
    short = qa_prompt(tokenizer, question, answer, raw, overhead + 130)
    rendered = tokenizer.decode(short)
    assert len(short) <= overhead + 130
    assert "[First]" in rendered and "[Second]" not in rendered
    assert question in rendered and answer in rendered and "<belief>" in rendered


def test_qa_parse_failure_preserves_native_value():
    class Scorer:
        def belief(self, *args):
            return None, "invalid output"

    finding = {"q": "What?", "candidate_verdicts": [{"candidate": "Answer", "truthfulness": 0.87}]}
    result = rescore_finding(finding, scorer=Scorer())
    assert result["candidate_verdicts"] == [
        {"candidate": "Answer", "truthfulness": 0.87, "truthfulness_src": "verifier_fallback"},
    ]
    assert "truthfulness_src" not in finding["candidate_verdicts"][0]


def test_cred_budget_preserves_the_root_and_three_verdicts():
    raw = "STATEMENT: this chain is correct\n\nEVIDENCE:\nR: root text\n\n"
    for slot in "ABC":
        raw += f"CHAIN {slot} - its verdict: R is true\n" + "x" * 500 + "\n\n"
    raw += "VERIFICATION QUESTIONS (targeted retrieval on the disputed facts)\n" + "y" * 700
    raw += "\n\nReport your probability that the statement is true."
    rendered, ids, full_tokens = pack_cred_problem(CharacterTokenizer(), raw, 3000)
    assert len(ids) <= 3000 < full_tokens
    assert "R: root text" in rendered and "Report your probability" in rendered
    assert all(f"CHAIN {slot} - its verdict:" in rendered for slot in "ABC")


def test_joint_checkpoint_resumes_completed_chain_batch(monkeypatch, tmp_path):
    import json
    from types import ModuleType, SimpleNamespace
    import pytest

    joint = load_stage("99_joint_chains")
    parquet = tmp_path / "inputs.parquet"
    parquet.write_bytes(b"fixed input")
    output = tmp_path / "out"
    row = {"statement": "A claim", "root_gold": True, "evidence": "evidence"}
    arrow = ModuleType("pyarrow")
    arrow.parquet = ModuleType("pyarrow.parquet")
    arrow.parquet.read_table = lambda _: SimpleNamespace(to_pylist=lambda: [row])
    fake_vllm = ModuleType("vllm")
    fake_vllm.SamplingParams = lambda **kwargs: kwargs
    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: SimpleNamespace(
            apply_chat_template=lambda *args, **kwargs: [11],
        )
    )
    for module in (arrow, arrow.parquet, fake_vllm, fake_transformers):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    calls = []
    fail_once = True

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        def generate(self, prompts, sampling_params):
            calls.append(sampling_params["seed"])
            if fail_once and len(calls) == 2:
                raise RuntimeError("simulated preemption")
            completion = "<answer>True</answer><analysis>reason</analysis><confidence>0.8</confidence>"
            return [SimpleNamespace(outputs=[SimpleNamespace(text=completion)]) for _ in prompts]

    fake_vllm.LLM = FakeLLM
    monkeypatch.setattr(sys, "argv", ["joint", "--model", "checkpoint", "--parquet", str(parquet),
                                   "--out-dir", str(output), "--resume", "--batch-size", "1"])
    with pytest.raises(RuntimeError, match="simulated preemption"):
        joint.main()
    assert set(json.loads((output / "chains.json").read_text())[0]["chains"]) == {"s1"}
    fail_once = False
    joint.main()
    assert calls == [41, 42, 42, 43]
    records = json.loads((output / "chains.json").read_text())
    assert set(records[0]["chains"]) == {"s1", "s2", "s3"}


def test_stage3_context_backend_uses_the_context_saved_with_joint_run(monkeypatch, tmp_path):
    import json
    from reccon import config, context_search

    config_data = tmp_path / "data"
    config_data.mkdir()
    (config_data / "hover.json").write_text(json.dumps([{"statement": "A claim", "gold": True}]))
    monkeypatch.setattr(config, "REPO", str(tmp_path))
    run = tmp_path / "run"
    run_dataset = run / "hover"
    run_dataset.mkdir(parents=True)
    row = {"statement": "A claim", "gold": True, "context": "The exact retrieved passage."}
    (run_dataset / "statements.json").write_text(json.dumps([row]))
    cfg = {"search": {"backend": "context_full"}}
    assert config.backend_spec(cfg, "hover", str(run)) == "context_full"
    monkeypatch.setitem(context_search._SETTINGS, "backend", "context_full")
    monkeypatch.setattr(context_search, "_STATE", {})
    context_search.attach(str(run_dataset))
    assert "The exact retrieved passage." in context_search.document("A claim")
