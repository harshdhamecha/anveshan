"""Hand-check page (anveshan.eval.question_review_page): sampling and what each card shows."""

from collections import Counter

import pytest

from anveshan.eval import question_review_page as p
from anveshan.eval.questions import Event

UCA = [Event("V1", "Shop", i, i * 10, i * 10 + 5, f"thing {i}") for i in range(4)]


def event(kind, n, video="V1", answer=None, **source):
    base = {"level": 1, "type": kind, "video": video, "event_id": f"{kind}-{n}", "answer": answer or {}}
    src = {"sentence_ids": [0, 1], "sentences": ["thing 0", "thing 1"], "match_ids": [0], **source}
    return {w: {**base, "wording": w, "question": f"{w} {n}", "source": dict(src)} for w in p.WORDINGS}


def test_sample_is_balanced_repeatable_and_spread_over_videos():
    evs = [event("find", n, f"V{n % 5}") for n in range(20)]
    evs += [event("order", n, f"V{n % 5}", {"value": "yes" if n % 4 else "no"}) for n in range(20)]
    evs += [event("never", n, f"V{n % 5}", same_category=n % 2 == 0) for n in range(20)]
    sizes = {"find": 5, "order": 4, "never": 6}
    got = p.sample_events(evs, sizes, 1)
    assert got == p.sample_events(evs, sizes, 1)
    assert Counter(e["easy"]["type"] for e in got) == sizes and len({e["easy"]["event_id"] for e in got}) == 15
    assert Counter(p.subtype(e["easy"]) for e in got if e["easy"]["type"] == "order") == {"yes": 2, "no": 2}
    assert Counter(e["easy"]["video"] for e in got) == {f"V{n}": 3 for n in range(5)}
    with pytest.raises(ValueError):
        p.sample_events(evs, {"find": 21}, 1)


def test_cards_show_the_right_moments():
    find = event("find", 1)
    find["hard"]["source"]["match_ids"] = [0, 3]
    c = p.card(find, UCA, "v.mp4")
    assert [(m["label"], m["start"]) for m in c["moments"]] == [("Answer", 0), ("Also accepted (hard)", 30)]
    c = p.card(event("next", 1), UCA, "v.mp4")
    assert [m["text"] for m in c["moments"]] == ["thing 0", "thing 1"]
    c = p.card(event("order", 1, answer={"value": "no"}), UCA, "v.mp4")
    assert c["answer"] == "no" and len(c["moments"]) == 2
    c = p.card(event("never", 1, same_category=True), UCA, "v.mp4")
    assert c["moments"] == [] and c["borrowed"] == "thing 0" and len(c["uca"]) == 4


def test_page_data_cannot_close_the_script():
    c = p.card(event("find", 1), UCA, "v.mp4")
    c["wordings"]["easy"] = "</script><b>"
    html = p.render([c], "q.json", 3)
    assert "/*DATA*/null" not in html and html.count("</script>") == 1
