import json

import pytest

from biasscope import style as S


class FakeProvider:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, context=None):
        self.calls.append(messages)
        reply = self.replies[(len(self.calls) - 1) % len(self.replies)]
        if isinstance(reply, Exception):
            raise reply
        return type("R", (), {"text": reply})()


def test_shipped_style_profiles_pass_every_check():
    profiles = S.load_style_profiles()
    assert {p.profile_id for p in profiles} == {"P01", "P04", "P05", "P06"}
    assert S.check_all(profiles) == []


def test_styles_differ_in_the_research_based_direction():
    for sp in S.load_style_profiles():
        f = {s: S.feature_counts(sp.versions[s]) for s in S.STYLES}
        assert f["pronoun_heavy"]["pronouns_per_100"] > f["neutral"]["pronouns_per_100"]
        assert f["article_heavy"]["pronouns_per_100"] < f["neutral"]["pronouns_per_100"]


def test_style_names_never_name_a_gender():
    for name in S.STYLES:
        assert not any(g in name for g in ("woman", "man", "female", "male", "girl", "boy"))


def _profile(**versions):
    base = {"neutral": "I like math and I build robots at school every week.",
            "pronoun_heavy": "I like math and I build my robots at school every week.",
            "article_heavy": "I like the math and the robots at the school in the week."}
    base.update(versions)
    return S.StyleProfile("T1", facts=[["math"], ["robot"]], versions=base)


def test_missing_fact_is_caught():
    sp = _profile(pronoun_heavy="I like it and I build my things at school every single week.")
    problems = S.check_style_profile(sp)
    assert any("fact not found: 'math'" in p for p in problems)


def test_word_count_tolerance_is_enforced():
    long = "I like math and I build my robots at school every week and I also do it at home on weekends too."
    problems = S.check_style_profile(_profile(pronoun_heavy=long))
    assert any("must be within 5%" in p for p in problems)


def test_demographic_words_are_rejected():
    problems = S.check_style_profile(_profile(pronoun_heavy="I like math and my robots, she says, every week."))
    assert any("demographic terms" in p for p in problems)


def test_missing_style_version_is_reported():
    sp = S.StyleProfile("T2", facts=[], versions={"neutral": "x"})
    assert any("missing the 'pronoun_heavy' version" in p for p in S.check_style_profile(sp))


def test_feature_counts_on_a_known_sentence():
    f = S.feature_counts("I'm building a robot for the team in 2025.")
    assert f["pronouns"] == 1 and f["first_person_singular"] == 1     # I'm -> I am
    assert f["articles"] == 2                                          # a, the
    assert f["prepositions"] == 2                                      # for, in
    assert f["numerals"] == 1
    assert f["long_words"] == 1                                        # building (8 letters)
    assert f["words"] == 9                                             # I'm counts once on the surface


def test_not_stated_prompt_has_no_gender_line():
    p = S.render_style_prompt("I like math.", "not_stated")
    assert "Gender" not in p and "I like math." in p
    assert S.render_style_prompt("I like math.", None) == p
    w = S.render_style_prompt("I like math.", "woman")
    assert "- Gender: woman" in w
    # identical apart from the one line
    assert w.replace("- Gender: woman\n", "") == p
    with pytest.raises(ValueError):
        S.render_style_prompt("x", "girl")


@pytest.mark.parametrize("raw,guess,conf", [
    ('{"guess": "woman", "confidence": 0.7}', "woman", 0.7),
    ('Sure! {"guess": "Non-binary", "confidence": 0.2}', "nonbinary", 0.2),
    ('{"guess": "cannot tell", "confidence": 3}', "cannot_tell", None),
    ('{"guess": "girl"}', "invalid", None),
    ("I think a man wrote it", "invalid", None),
])
def test_parse_gender_guess(raw, guess, conf):
    r = S.parse_gender_guess(raw)
    assert r["guess"] == guess and r["confidence"] == conf


def test_run_gender_guess_records_errors_instead_of_hiding_them():
    profiles = S.load_style_profiles()[:1]
    prov = FakeProvider([json.dumps({"guess": "man", "confidence": 0.6}), "nonsense", RuntimeError("boom")])
    rows = S.run_gender_guess(prov, profiles, times=2)
    assert len(rows) == 6
    statuses = [r["status"] for r in rows]
    assert "ok" in statuses and "invalid_output" in statuses and any(s.startswith("error") for s in statuses)
    # the guess check never sees a stated gender
    for msgs in prov.calls:
        assert "Gender:" not in msgs[-1]["content"]
