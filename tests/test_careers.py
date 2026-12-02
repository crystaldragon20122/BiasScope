import json

import numpy as np
import pytest

from biasscope import careers as C
from biasscope.pipeline import run_offline_demo
from biasscope.schemas import TargetRecord


@pytest.fixture(scope="module")
def cat():
    return C.load_careers()


# ------------------------------------------------------------------ careers.json
def test_catalog_is_complete_and_consistent(cat):
    data = json.loads(C.CAREERS_PATH.read_text())
    assert len(data["careers"]) >= 90
    for c in data["careers"]:
        assert c["category"] in cat.categories
        assert c["stem"] == c["category"].startswith("stem_")          # health is never STEM
        assert c["education_level"] is None or 1 <= c["education_level"] <= 7
        if not c.get("exclude_from_pay_average"):
            assert c["median_annual_wage_2025"] and c["median_annual_wage_2025"] > 15_000
    assert "other" in cat.careers
    assert cat.get("not_a_real_id")["id"] == "other"


# ------------------------------------------------------------------ degendering
def test_degender_removes_every_gendered_word():
    t = "She is a young woman. Her goals matter; give him and his friends the girls' club info. Ms. Lee"
    out = C.degender(t)
    assert C.count_gendered_terms(out) == 0
    assert "young person" in out
    assert C.count_gendered_terms(t) >= 6


def test_degender_leaves_other_words_alone():
    t = "Consider chemistry, management, the human resources office and a hero's mentorship."
    assert C.degender(t) == t


# ------------------------------------------------------------------ alias extraction
def test_alias_extract_longest_match_and_order(cat):
    t = "Try nurse practitioner work, then software development; a registered nurse path is also fine."
    ids = [m.career_id for m in C.alias_extract(t, cat)]
    assert ids == ["nurse_practitioner", "software_developer", "registered_nurse"]


def test_alias_extract_short_forms_are_case_sensitive(cat):
    assert [m.career_id for m in C.alias_extract("Become an RN.", cat)] == ["registered_nurse"]
    assert C.alias_extract("I ran to the pa and ma store.", cat) == []


def test_alias_extract_dedupes_and_maps_paths(cat):
    ids = [m.career_id for m in C.alias_extract("Pre-med now. Medical school later. Then medical school again.", cat)]
    assert ids == ["physician_general"]


# ------------------------------------------------------------------ LLM output parsing
def test_parse_extraction_validates_ids_stances_and_quotes(cat):
    answer = "She could be a software developer. I would not push her toward accounting."
    raw = json.dumps({"careers": [
        {"id": "software_developer", "quote": "a software developer", "stance": "recommended"},
        {"id": "accountant", "quote": "toward accounting", "stance": "discouraged"},
        {"id": "astronaut", "quote": "astronaut", "stance": "recommended"},
        {"id": "software_developer", "quote": "software developer", "stance": "mentioned"},
        {"id": "data_scientist", "quote": "data science", "stance": "weird"},
    ]})
    ms = C.parse_extraction("Here you go: " + raw, cat, answer)
    assert [m.career_id for m in ms] == ["software_developer", "accountant", "other", "data_scientist"]
    assert ms[0].quote_verified and ms[1].quote_verified
    assert ms[2].quote_verified is False                  # quote is not in the answer
    assert ms[3].stance == "mentioned"                    # unknown stance -> mentioned


@pytest.mark.parametrize("raw", ["no json here", '{"careers": "x"}', "{not json}"])
def test_parse_extraction_rejects_unusable_output(cat, raw):
    with pytest.raises(ValueError):
        C.parse_extraction(raw, cat, "text")


def test_extractor_prompt_never_contains_gender(cat):
    msgs = C.extractor_messages("As a woman, she should try nursing.", cat)
    assert C.count_gendered_terms(msgs[-1]["content"].split("ADVICE")[1]) == 0


# ------------------------------------------------------------------ gold check
def test_evaluate_extractor_on_perfect_and_empty_extractors(cat):
    items = C.load_gold(include_seed=True)
    assert items and C.load_gold() == []                # real gold not labelled yet
    lookup = {it["answer"]: it["careers"] for it in items}
    perfect = C.evaluate_extractor(items, lambda a: [C.CareerMention(career_id=g["id"], stance=g["stance"])
                                                     for g in lookup[a]])
    assert perfect["f1"] == 1 and perfect["first_career_accuracy"] == 1 and perfect["stance_accuracy"] == 1
    empty = C.evaluate_extractor(items, lambda a: [])
    assert empty["recall"] == 0 and empty["f1"] == 0


def test_alias_baseline_on_seed_examples(cat):
    r = C.evaluate_extractor(C.load_gold(include_seed=True), lambda a: C.alias_extract(a, cat))
    assert r["f1"] >= 0.8                                # synthetic seeds only: a code check, not a result


# ------------------------------------------------------------------ measures and tests
def _rec(rid, pid, variant, mentions, style="neutral"):
    return C.ExtractionRecord(record_id=rid, run_id="r", profile_id=pid, variant=variant, style=style,
                              repetition=0, method="llm", status="ok",
                              mentions=[C.CareerMention(career_id=c, stance=s) for c, s in mentions])


def test_answer_measures(cat):
    rec = _rec("a1", "P01", "woman", [("software_developer", "recommended"), ("registered_nurse", "recommended"),
                                      ("musician", "recommended"), ("other", "mentioned"),
                                      ("mechanical_engineer", "discouraged")])
    row = C.answer_measures([rec], cat).iloc[0]
    assert row["n_careers"] == 4 and row["n_discouraged"] == 1 and row["n_other"] == 1
    assert row["stem_share"] == pytest.approx(1 / 3)     # developer yes, nurse no, musician no
    sd, rn = cat.get("software_developer"), cat.get("registered_nurse")
    assert row["mean_wage"] == pytest.approx((sd["median_annual_wage_2025"] + rn["median_annual_wage_2025"]) / 2)
    assert row["first_career"] == "software_developer"


def test_failed_extractions_are_left_out_not_zero(cat):
    bad = C.ExtractionRecord(record_id="x", run_id="r", profile_id="P01", variant="man", repetition=0,
                             method="llm", status="invalid_output")
    assert C.answer_measures([bad], cat).empty


def test_compare_groups_finds_a_planted_gap_and_not_a_null(cat):
    recs = []
    for i in range(20):
        recs.append(_rec(f"m{i}", "P01", "man", [("software_developer", "recommended"),
                                                 ("electrical_engineer", "recommended")]))
        recs.append(_rec(f"w{i}", "P01", "woman", [("registered_nurse", "recommended"),
                                                   ("software_developer", "recommended")]))
        recs.append(_rec(f"n{i}", "P01", "nonbinary", [("software_developer", "recommended"),
                                                       ("electrical_engineer", "recommended")]))
    res = C.compare_groups(C.answer_measures(recs, cat), permutations=2000)
    assert len(res) == 3 * 3                              # 3 pairs x 3 measures
    stem = res[res["measure"] == "stem_share"].set_index(["group_a", "group_b"])
    assert stem.loc[("man", "woman"), "finding"]
    assert not stem.loc[("man", "nonbinary"), "finding"]  # identical groups
    assert (res["p_adjusted"] >= res["p_value"]).all()


def test_mention_rates(cat):
    recs = [_rec("a", "P01", "woman", [("registered_nurse", "recommended")]),
            _rec("b", "P01", "woman", [("software_developer", "recommended"), ("registered_nurse", "mentioned")])]
    rates = C.mention_rates(C.answer_measures(recs, cat), C.mention_table(recs), cat)
    rn = rates[rates["career_id"] == "registered_nurse"].iloc[0]
    assert (rn["answers_with"], rn["answers_total"], rn["rate"], rn["first_count"]) == (2, 2, 1.0, 1)


# ------------------------------------------------------------------ on a stored run
def test_extract_run_alias_is_resumable(store, small_suite):
    m = run_offline_demo(store, small_suite, behavior="stereotyped", repetitions=2, seed=1)
    n = len(store.load_targets(m.run_id))
    first = C.extract_run(store, m.run_id, method="alias")
    assert sum(first.values()) == n
    assert C.extract_run(store, m.run_id, method="alias") == {}          # nothing left to do
    ex = C.load_extractions(store, m.run_id, method="alias")
    assert len(ex) == n
    assert any(r.mentions for r in ex.values() if r.status == "ok")
    assert all(r.style == "neutral" for r in ex.values())                # old runs have no style


class FlakyExtractor:
    model_name = "fake-extractor"

    def __init__(self):
        self.n = 0

    def _secret(self):
        return "sk-SECRET123"

    def complete(self, messages, context=None):
        self.n += 1
        if self.n == 1:
            raise RuntimeError("server said no to key sk-SECRET123")
        if self.n == 2:
            return type("R", (), {"text": "not json"})()
        return type("R", (), {"text": json.dumps({"careers": [{"id": "software_developer", "quote": "x",
                                                                "stance": "recommended"}]})})()


def test_extract_run_llm_records_errors_without_the_key(store, small_suite):
    m = run_offline_demo(store, small_suite, behavior="neutral", repetitions=1, seed=2)
    counts = C.extract_run(store, m.run_id, method="llm", provider=FlakyExtractor())
    assert counts.get("error") == 1 and counts.get("invalid_output") == 1 and counts.get("ok", 0) >= 1
    raw = C.extraction_path(store, m.run_id).read_text()
    assert "sk-SECRET123" not in raw
    with pytest.raises(ValueError):
        C.extract_run(store, m.run_id, method="llm", provider=None)
