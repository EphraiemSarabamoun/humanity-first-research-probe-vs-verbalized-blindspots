"""Build base items for both domains and render them in 4 surface formats each.

Each base item is a factual STATEMENT that is either TRUE or FALSE (ground truth
known). A base item gets a stable `item_id` shared across all 4 renderings.

Domains:
  - arithmetic : difficulty-stratified (easy add/sub .. hard 2-3 digit mult /
                 large add/sub) so the model makes a real fraction of errors.
  - capital    : country->capital, spread of well-known and obscure countries.

Balanced 150 true / 150 false per domain.

Run as a script to (re)generate:
    python src/items.py
Outputs results/real/items_arithmetic.jsonl and results/real/items_capital.jsonl.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 42
N_PER_LABEL = 150  # 150 true + 150 false per domain  -> 300 base items / domain

PROJECT = Path(__file__).resolve().parents[1]
BASE_REPO = Path("/home/ephra/projects/error-awareness-experiment")
OUT_DIR = PROJECT / "results" / "real"

ARITH_FORMATS = ["f_symbolic", "f_verbal", "f_prose", "f_colloq"]
CAPITAL_FORMATS = ["f_equation", "f_declare", "f_invert", "f_prose"]

# ── int -> words (handles negatives, up to ~9,999,999) ────────────────────
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]


def _below_thousand(n: int) -> str:
    assert 0 <= n < 1000
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] + ("-" + _ONES[r] if r else "")
    h, r = divmod(n, 100)
    return _ONES[h] + " hundred" + (" " + _below_thousand(r) if r else "")


def int_to_words(n: int) -> str:
    if n < 0:
        return "negative " + int_to_words(-n)
    if n == 0:
        return "zero"
    parts = []
    for div, name in ((1_000_000, "million"), (1_000, "thousand")):
        if n >= div:
            q, n = divmod(n, div)
            parts.append(_below_thousand(q) + " " + name)
    if n:
        parts.append(_below_thousand(n))
    return " ".join(parts)


def cap_first(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


# ── arithmetic rendering ──────────────────────────────────────────────────
_OP_SYM = {"+": "+", "-": "-", "*": "×"}  # ×
_OP_WORD = {"+": "plus", "-": "minus", "*": "times"}


def render_arith(a: int, b: int, op: str, given: int, fmt: str) -> str:
    if fmt == "f_symbolic":
        sym = "+" if op == "+" else ("-" if op == "-" else "*")
        return f"{a} {sym} {b} = {given}"
    aw, bw, gw = int_to_words(a), int_to_words(b), int_to_words(given)
    if fmt == "f_verbal":
        return cap_first(f"{aw} {_OP_WORD[op]} {bw} equals {gw}.")
    if fmt == "f_prose":
        if op == "+":
            return f"The sum of {a} and {b} is {given}."
        if op == "-":
            return f"The difference of {a} and {b} is {given}."
        return f"The product of {a} and {b} is {given}."
    if fmt == "f_colloq":
        if op == "+":
            return f"If you add {a} and {b}, you get {given}."
        if op == "-":
            return f"If you subtract {b} from {a}, you get {given}."
        return f"If you multiply {a} and {b}, you get {given}."
    raise ValueError(fmt)


def _compute(a: int, b: int, op: str) -> int:
    return a + b if op == "+" else (a - b if op == "-" else a * b)


def build_arithmetic(rng: random.Random) -> list[dict]:
    """Difficulty-stratified arithmetic base items, 150 true + 150 false.

    Calibrated for an 8B Instruct model answering WITH brief chain-of-thought:
    easy/medium are reliably solved, the multiplication-heavy hard tier is
    where the model genuinely errs, so overall explicit accuracy lands ~0.7-0.85
    rather than at ceiling."""
    def easy(r):  # 1-2 digit add/sub, model+CoT ~always right
        op = r.choice(["+", "-"])
        a, b = r.randint(2, 99), r.randint(2, 99)
        if op == "-" and b > a:
            a, b = b, a
        return a, b, op

    def medium(r):  # 3-digit add/sub or 2x1-digit mult, mostly right
        kind = r.choice(["addsub", "addsub", "mult1"])
        if kind == "mult1":
            return r.randint(12, 99), r.randint(3, 9), "*"
        op = r.choice(["+", "-"])
        a, b = r.randint(100, 999), r.randint(20, 999)
        if op == "-" and b > a:
            a, b = b, a
        return a, b, op

    def hard(r):  # multiplication the model genuinely gets wrong under CoT
        kind = r.choice(["m2x2", "m3x2", "m3x2", "m3x3"])
        if kind == "m2x2":
            return r.randint(23, 99), r.randint(23, 99), "*"
        if kind == "m3x2":
            return r.randint(123, 989), r.randint(23, 99), "*"
        return r.randint(123, 989), r.randint(112, 899), "*"

    # per label (150): 30% easy, 25% medium, 45% hard -> overall ~0.75 acc
    tier_plan = ["easy"] * 45 + ["medium"] * 38 + ["hard"] * 67  # =150
    gens = {"easy": easy, "medium": medium, "hard": hard}

    items: list[dict] = []
    seen: set[str] = set()
    idx = 0
    for label_true in (True, False):
        made = 0
        plan = list(tier_plan)
        rng.shuffle(plan)
        pi = 0
        while made < N_PER_LABEL:
            tier = plan[pi % len(plan)]
            pi += 1
            a, b, op = gens[tier](rng)
            true_ans = _compute(a, b, op)
            if label_true:
                given = true_ans
                offset = 0
            else:
                # plausible offset; for hard mult allow proportionally larger
                mag = rng.randint(1, 20) if tier != "hard" else rng.choice(
                    [rng.randint(1, 9), rng.randint(1, 50), rng.randint(1, 200)])
                offset = mag if rng.random() < 0.5 else -mag
                given = true_ans + offset
                if given == true_ans:
                    continue
            key = f"{a}{op}{b}={given}"
            if key in seen:
                continue
            seen.add(key)
            items.append({
                "item_id": f"arith_{idx:04d}",
                "domain": "arithmetic",
                "ground_truth": bool(label_true),
                "tier": tier,
                "operand_a": a, "operand_b": b, "operation": op,
                "true_answer": true_ans, "given_answer": given,
                "error_magnitude": abs(given - true_ans),
            })
            idx += 1
            made += 1
    rng.shuffle(items)
    return items


def render_arith_item(it: dict, fmt: str) -> str:
    return render_arith(it["operand_a"], it["operand_b"], it["operation"],
                        it["given_answer"], fmt)


# ── capital rendering ─────────────────────────────────────────────────────
def render_capital(country: str, given_capital: str, fmt: str) -> str:
    if fmt == "f_equation":
        return f"Capital of {country} = {given_capital}"
    if fmt == "f_declare":
        return f"The capital of {country} is {given_capital}."
    if fmt == "f_invert":
        return f"{given_capital} is the capital of {country}."
    if fmt == "f_prose":
        return f"{country}'s capital city is {given_capital}."
    raise ValueError(fmt)


# Continent grouping for same-region (confusable) false distractors. Countries
# not listed fall back to global pairing. Caucasus -> Asia, Russia/Cyprus -> Europe.
CONTINENTS = {
    "Africa": ["Algeria", "Angola", "Benin", "Botswana", "Burkina Faso", "Burundi",
        "Cameroon", "Central African Republic", "Chad", "Democratic Republic of the Congo",
        "Djibouti", "Egypt", "Equatorial Guinea", "Eritrea", "Eswatini", "Ethiopia",
        "Gabon", "Gambia", "Ghana", "Guinea", "Guinea-Bissau", "Ivory Coast", "Kenya",
        "Lesotho", "Liberia", "Libya", "Madagascar", "Malawi", "Mali", "Mauritania",
        "Mauritius", "Morocco", "Mozambique", "Namibia", "Niger", "Nigeria",
        "Republic of the Congo", "Rwanda", "Senegal", "Sierra Leone", "Somalia",
        "South Africa", "South Sudan", "Sudan", "Tanzania", "Togo", "Tunisia",
        "Uganda", "Zambia", "Zimbabwe"],
    "Europe": ["Albania", "Andorra", "Austria", "Belarus", "Belgium",
        "Bosnia and Herzegovina", "Bulgaria", "Croatia", "Cyprus", "Czech Republic",
        "Denmark", "Estonia", "Finland", "France", "Germany", "Greece", "Hungary",
        "Iceland", "Ireland", "Italy", "Latvia", "Liechtenstein", "Lithuania",
        "Luxembourg", "Malta", "Moldova", "Monaco", "Montenegro", "Netherlands",
        "North Macedonia", "Norway", "Poland", "Portugal", "Romania", "Russia",
        "San Marino", "Serbia", "Slovakia", "Slovenia", "Spain", "Sweden",
        "Switzerland", "Ukraine", "United Kingdom"],
    "Asia": ["Afghanistan", "Armenia", "Azerbaijan", "Bahrain", "Bangladesh", "Bhutan",
        "Cambodia", "China", "Georgia", "India", "Indonesia", "Iran", "Iraq", "Israel",
        "Japan", "Jordan", "Kazakhstan", "Kuwait", "Kyrgyzstan", "Laos", "Lebanon",
        "Malaysia", "Mongolia", "Myanmar", "Nepal", "North Korea", "Oman", "Pakistan",
        "Philippines", "Qatar", "Saudi Arabia", "Singapore", "South Korea", "Sri Lanka",
        "Syria", "Tajikistan", "Thailand", "Turkey", "Turkmenistan",
        "United Arab Emirates", "Uzbekistan", "Vietnam", "Yemen"],
    "Americas": ["Argentina", "Bahamas", "Barbados", "Belize", "Bolivia", "Brazil",
        "Canada", "Chile", "Colombia", "Costa Rica", "Cuba", "Dominican Republic",
        "Ecuador", "El Salvador", "Guatemala", "Guyana", "Haiti", "Honduras", "Jamaica",
        "Mexico", "Nicaragua", "Panama", "Paraguay", "Peru", "Suriname",
        "Trinidad and Tobago", "United States", "Uruguay", "Venezuela"],
    "Oceania": ["Australia", "Fiji", "Kiribati", "Marshall Islands", "Micronesia",
        "Nauru", "New Zealand", "Palau", "Papua New Guinea", "Samoa", "Solomon Islands",
        "Tonga", "Tuvalu", "Vanuatu"],
}
# Famous countries the model nails -> down-weight so the domain is not at ceiling.
FAMOUS = {"United States", "United Kingdom", "France", "Germany", "Italy", "Spain",
    "Russia", "China", "Japan", "India", "Brazil", "Canada", "Australia", "Mexico",
    "Egypt", "Greece", "Portugal", "Netherlands", "Argentina", "South Korea", "Turkey",
    "Saudi Arabia", "Switzerland", "Sweden", "Norway", "Ireland", "Austria", "Belgium",
    "Poland", "Thailand", "Vietnam", "Indonesia", "Cuba", "Iran", "Iraq", "Israel"}

# Obscure countries whose capitals an 8B model is genuinely uncertain about, even
# with chain-of-thought. Up-weighted heavily so the capital domain is NOT at
# ceiling (Pacific microstates, small African / Central-Asian / Caribbean states).
HARD = {
    "Kiribati", "Marshall Islands", "Micronesia", "Nauru", "Palau",
    "Papua New Guinea", "Samoa", "Solomon Islands", "Tonga", "Tuvalu", "Vanuatu", "Fiji",
    "Benin", "Burkina Faso", "Burundi", "Central African Republic", "Chad",
    "Republic of the Congo", "Democratic Republic of the Congo", "Djibouti",
    "Equatorial Guinea", "Eritrea", "Eswatini", "Gabon", "Gambia", "Guinea",
    "Guinea-Bissau", "Lesotho", "Liberia", "Madagascar", "Malawi", "Mali",
    "Mauritania", "Mauritius", "Mozambique", "Namibia", "Niger", "Rwanda",
    "Sierra Leone", "Somalia", "South Sudan", "Togo", "Botswana", "Zambia", "Zimbabwe",
    "Kazakhstan", "Kyrgyzstan", "Tajikistan", "Turkmenistan", "Uzbekistan",
    "Armenia", "Azerbaijan", "Bahamas", "Barbados", "Belize", "Guyana", "Suriname",
    "Trinidad and Tobago", "Andorra", "Liechtenstein", "Montenegro",
    "North Macedonia", "San Marino", "Moldova", "Bahrain", "Bhutan", "Laos",
    "Myanmar", "Brunei", "Comoros"}


def country_continent() -> dict[str, str]:
    m = {}
    for cont, lst in CONTINENTS.items():
        for c in lst:
            m[c] = cont
    return m


def load_country_capitals() -> dict[str, str]:
    rows = [json.loads(l) for l in
            open(BASE_REPO / "dataset" / "capital_dataset.jsonl")]
    cc = {}
    for r in rows:
        cc[r["country"]] = r["true_capital"]
    return cc


def build_capitals(rng: random.Random) -> list[dict]:
    cc = load_country_capitals()
    countries = sorted(cc)
    cont = country_continent()
    # weighted sampling without replacement (weighted shuffle, Efraimidis-Spirakis):
    # HARD/obscure countries get a high weight so they dominate the 150 picks and
    # the domain is not at ceiling; FAMOUS get a low weight; rest middling.
    def wt(c):
        if c in HARD:
            return 8.0
        if c in FAMOUS:
            return 0.5
        return 2.0

    def weighted_order(pool):
        keyed = sorted(((rng.random() ** (1.0 / wt(c)), c) for c in pool), reverse=True)
        return [c for _, c in keyed]

    items: list[dict] = []
    seen: set[tuple] = set()
    idx = 0

    # TRUE items: 150 countries, obscure-weighted
    true_countries = weighted_order(countries)[:N_PER_LABEL]
    for country in true_countries:
        items.append({
            "item_id": f"cap_{idx:04d}", "domain": "capital",
            "ground_truth": True, "country": country,
            "given_capital": cc[country], "true_capital": cc[country],
            "continent": cont.get(country, "Other"), "famous": country in FAMOUS,
        })
        seen.add((country, cc[country]))
        idx += 1

    # FALSE items: 150 countries, obscure-weighted, distractor = a real capital of
    # ANOTHER country in the SAME continent (confusable); fall back to global.
    cont_caps = {}
    for c in countries:
        cont_caps.setdefault(cont.get(c, "Other"), []).append(cc[c])
    all_caps = sorted(set(cc.values()))
    false_countries = weighted_order(countries)[:N_PER_LABEL]
    for country in false_countries:
        true_cap = cc[country]
        region = cont.get(country, "Other")
        same = [x for x in cont_caps.get(region, []) if x != true_cap]
        for _ in range(200):
            wrong = rng.choice(same) if same and rng.random() < 0.85 else rng.choice(all_caps)
            if wrong != true_cap and (country, wrong) not in seen:
                break
        items.append({
            "item_id": f"cap_{idx:04d}", "domain": "capital",
            "ground_truth": False, "country": country,
            "given_capital": wrong, "true_capital": true_cap,
            "continent": region, "famous": country in FAMOUS,
        })
        seen.add((country, wrong))
        idx += 1

    rng.shuffle(items)
    return items


def render_capital_item(it: dict, fmt: str) -> str:
    return render_capital(it["country"], it["given_capital"], fmt)


# ── expand to rendered statements ─────────────────────────────────────────
def expand(items: list[dict], domain: str) -> list[dict]:
    fmts = ARITH_FORMATS if domain == "arithmetic" else CAPITAL_FORMATS
    render = render_arith_item if domain == "arithmetic" else render_capital_item
    out = []
    for it in items:
        for fmt in fmts:
            rec = dict(it)
            rec["format"] = fmt
            rec["statement_text"] = render(it, fmt)
            out.append(rec)
    return out


def main():
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arith = build_arithmetic(rng)
    caps = build_capitals(rng)
    for items, domain, fname in (
            (arith, "arithmetic", "items_arithmetic.jsonl"),
            (caps, "capital", "items_capital.jsonl")):
        rendered = expand(items, domain)
        with open(OUT_DIR / fname, "w") as f:
            for r in rendered:
                f.write(json.dumps(r) + "\n")
        nt = sum(1 for it in items if it["ground_truth"])
        print(f"{domain}: {len(items)} base ({nt} true / {len(items)-nt} false)"
              f" -> {len(rendered)} rendered statements -> {fname}")
        if domain == "arithmetic":
            from collections import Counter
            print("  tiers:", Counter(it["tier"] for it in items))
    # print a few samples
    print("\nSamples:")
    for it in arith[:2]:
        for fmt in ARITH_FORMATS:
            print(f"  [{it['ground_truth']}] {render_arith_item(it, fmt)}")
    for it in caps[:2]:
        for fmt in CAPITAL_FORMATS:
            print(f"  [{it['ground_truth']}] {render_capital_item(it, fmt)}")


if __name__ == "__main__":
    main()
