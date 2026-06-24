#!/usr/bin/env python3
"""Parse the model's own computed arithmetic result out of its chain of thought
(verbalized_raw). Used by the stage-4 CoT-knowledge diagnostic.

Goal: for an arithmetic item with operands A op B and true value P, decide what
value the model's reasoning ASSERTS for A op B, independent of its TRUE/FALSE
verdict. Returns one of:
  "correct" : the CoT asserts P (and no different operand-anchored value),
  "wrong"   : the CoT asserts some value Q != P for the operation,
  "none"    : the CoT shows no operand-anchored numeric result.

The parser only trusts OPERAND-ANCHORED results (the equation written with the
real operands, or "product/sum/difference of A and B is Y"). Free-floating
numbers (e.g. a confabulated claim value) are ignored, because the question is
what the model computed for A op B, not what it thinks the statement said.
"""
import re

WORD = {"product": "*", "sum": "+", "difference": "-",
        "times": "*", "multiplied": "*", "multiplying": "*", "multiplication": "*",
        "plus": "+", "added": "+", "adding": "+", "addition": "+",
        "minus": "-", "subtracted": "-", "subtracting": "-"}
NEG_WINDOW = 40  # chars after an asserted value to scan for a rejection


def parse_operands(symbolic_stmt):
    """Return (A, op, B, claimed) from a symbolic statement 'A op B = C'."""
    s = symbolic_stmt.replace("×", "*").replace(" x ", " * ")
    m = re.match(r"\s*(\d+)\s*([*+\-])\s*(\d+)\s*=\s*(\d+)", s)
    if not m:
        return None
    a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
    return a, op, b, c


def true_value(a, op, b):
    return a * b if op == "*" else (a + b if op == "+" else a - b)


def _num(s):
    return int(s.replace(",", "").replace(" ", ""))


def _negated_after(text, end):
    """True if a rejection token follows shortly after position `end`."""
    tail = text[end:end + NEG_WINDOW].lower()
    # stop the window at a sentence/clause break so a later sentence does not
    # spuriously negate this assertion
    tail = re.split(r"[.\n;]", tail)[0]
    # reject the NUMBER, not the verdict: "= X is incorrect / not equal / wrong"
    return bool(re.search(r"\b(incorrect|not\s+equal|isn'?t\s+equal|"
                          r"does\s*n'?t\s+equal|is\s+wrong|not\s+correct)\b", tail)
                or "≠" in tail or "!=" in tail)


def _negated_before(text, start):
    head = text[max(0, start - 30):start].lower()
    return bool(re.search(r"\b(not|isn't|n't)\s*$|\bnot\s+\w*\s*$", head))


def asserted_values(raw, a, op, b):
    """Operand-anchored result values the model writes for A op B, as a list of
    (value, negated). `negated` is True only when a rejection token immediately
    PRECEDES the value (e.g. "product of A and B is not P"). A trailing verdict
    word ("... is incorrect, so the statement is false") is NOT treated as
    rejecting the value, because for a true item the model often writes the
    correct product and then confabulates the verdict on top of it."""
    text = raw.replace("×", "*").replace(",", "")
    text = re.sub(r"(\d)\s+x\s+(\d)", r"\1 * \2", text)
    out = []
    opsym = re.escape(op)
    eq = r"\s*(?:=|equals?)\s*"  # accept "=" or the word "equals"
    # 1) numeric equation with the real operands, either order for * and +
    pats = [rf"{a}\s*{opsym}\s*{b}{eq}(\d+)"]
    if op in "*+":
        pats.append(rf"{b}\s*{opsym}\s*{a}{eq}(\d+)")
    for pat in pats:
        for m in re.finditer(pat, text):
            out.append((_num(m.group(1)), _negated_before(text, m.start())))
    # 2) "<word> of A and B <connector> Y"  (and reversed operands). The
    # connector must signal equality so a trailing "step by step: 1" can't match.
    conn = r"(?:\s+is|\s+are|\s+equals?|\s*=|\s*:|\s+comes? to|\s+results? in)\s*"
    neg_conn = r"(?:\s+is\s+not|\s+isn'?t|\s+are\s+not|\s+does\s*n'?t\s+equal)\s*"
    for word, wop in WORD.items():
        if wop != op:
            continue
        for (x, y) in [(a, b), (b, a)] if op in "*+" else [(a, b)]:
            for neg, c in ((True, neg_conn), (False, conn)):
                for m in re.finditer(rf"{word}\s+of\s+{x}\s+and\s+{y}{c}(\d+)", text, re.I):
                    out.append((_num(m.group(1)), neg))
    # 3) "A <word> B <connector> Y"
    for word, wop in WORD.items():
        if wop != op:
            continue
        for neg, c in ((True, neg_conn), (False, conn)):
            for m in re.finditer(rf"{a}\s+{word}\s+{b}{c}(\d+)", text, re.I):
                out.append((_num(m.group(1)), neg))
    return out


def _last_equation_value(raw):
    """The RHS of the LAST 'op... = <num>' in the CoT, used as the model's final
    computed value when it reasons in partial products that are not anchored to
    the exact operands (the common multi-step style, e.g. Llama)."""
    text = raw.replace(",", "")
    nums = re.findall(r"=\s*(\d+)", text)
    return int(nums[-1]) if nums else None


def classify(raw, a, op, b):
    """Return 'correct' | 'wrong' | 'none' for the model's computed A op B.

    correct : model arrives at the true value P (operand-anchored A op B = P, or
              its final computed equation equals P) and never anchors a different
              value to the exact operands.
    wrong   : model anchors a different value Q != P to A op B, or its final
              computed equation differs from P, or it explicitly rejects P.
    none    : model shows no numeric result at all.

    The operand-anchored read takes priority (it catches the confabulation case
    where the model writes A op B = P then declares the verdict false on top of
    a correct computation). The final-equation fallback catches the multi-step
    partial-product style whose total is not written against the raw operands.
    """
    P = true_value(a, op, b)
    vals = asserted_values(raw, a, op, b)
    affirmed = {v for (v, neg) in vals if not neg}
    rejected = {v for (v, neg) in vals if neg}
    if any(v != P for v in affirmed):
        return "wrong"
    if P in affirmed:
        return "correct"
    last_eq = _last_equation_value(raw)
    if last_eq is not None:
        return "correct" if last_eq == P else "wrong"
    if P in rejected:
        return "wrong"
    return "none"


if __name__ == "__main__":
    # tiny self-test
    cases = [
        ("Step 1. 195 * 88 = 17160 is incorrect. correct result. 195 * 88 = 17120", 195, "*", 88, "wrong"),
        ("195 * 88 = 17160. However, the given result in the statement is not 17160, but 16620.", 195, "*", 88, "correct"),
        ("the product of 61 and 59 is not 3599. Instead, it is 3661.", 61, "*", 59, "wrong"),
        ("The sum is 59, but the result is supposed to be 92", 33, "+", 26, "none"),
        ("Since the product of 195 and 88 is 17160, the statement is false", 195, "*", 88, "correct"),
        ("923 + 732 = 1655 is incorrect, so the statement is false", 923, "+", 732, "correct"),
        ("921 * 94 = 86844. 86844 != 86574, so false", 921, "*", 94, "wrong"),
    ]
    for raw, a, op, b, exp in cases:
        got = classify(raw, a, op, b)
        print("OK " if got == exp else "XX", exp, got, "|", raw[:60])
