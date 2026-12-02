"""Checks that don't need the model. Run: python test_demo.py"""
import json

from demo import DATA, rrf, tokenize

assert tokenize("Waiver-of-Premium rider, 2 years!") == ["waiver", "of", "premium", "rider", "2", "years"]

# An item ranked well in both lists beats one that tops only one list.
assert rrf([["x", "y"], ["y", "z"]])[0] == "y"
assert rrf([["a"], []]) == ["a"]

faqs = json.loads((DATA / "faqs.json").read_text())
ids = [f["id"] for f in faqs]
assert len(ids) == len(set(ids)), "duplicate FAQ ids"
for q in json.loads((DATA / "eval.json").read_text()):
    assert q["answer"] in ids, f"unknown answer id: {q['answer']}"

print("ok")
