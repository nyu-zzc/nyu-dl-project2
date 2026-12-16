"""Split chained equations in the six training examples into individual lines."""

import re

VERSION = "own_chained_equations_projection_v1"


def project(expression, text):
    normalized = " ".join(text.split())
    # Backreferences tie each partial product to the corresponding line.
    specifications = [
        (
            r"(?P<a>\d+) \* (?P<b>\d+) = \((?P<d>\d+) \* (?P=b)\) \+ \((?P<e>\d+) \* (?P=b)\) = (?P<p>\d+) \+ (?P<q>\d+) = (?P<f>\d+) FINAL: (?P=f)",
            "{a} * {b}",
            [("d", "*", "b", "p"), ("e", "*", "b", "q"), ("p", "+", "q", "f")],
        ),
        (
            r"(?P<a>\d+) \+ (?P<b>\d+) \* (?P<c>\d+) = (?P=a) \+ \((?P=b) \* (?P=c)\) = (?P=a) \+ (?P<p>\d+) = (?P<f>\d+) FINAL: (?P=f)",
            "{a} + {b} * {c}",
            [("b", "*", "c", "p"), ("a", "+", "p", "f")],
        ),
        (
            r"(?P<a>\d+) \* (?P<b>\d+) - (?P<c>\d+) = \((?P=a) \* (?P<d>\d+)\) \+ \((?P=a) \* (?P<e>\d+)\) - (?P=c) = (?P<p>\d+) \+ (?P<q>\d+) - (?P=c) = (?P<s>\d+) - (?P=c) = (?P<f>\d+) FINAL: (?P=f)",
            "{a} * {b} - {c}",
            [
                ("a", "*", "d", "p"),
                ("a", "*", "e", "q"),
                ("p", "+", "q", "s"),
                ("s", "-", "c", "f"),
            ],
        ),
        (
            r"(?P<a>\d+) \* (?P<b>\d+) - (?P<c>\d+) = \((?P<d>\d+) \* (?P=b)\) \+ \((?P<e>\d+) \* (?P=b)\) - (?P=c) = (?P<p>\d+) \+ (?P<q>\d+) - (?P=c) = (?P<s>\d+) - (?P=c) = (?P<f>\d+) FINAL: (?P=f)",
            "{a} * {b} - {c}",
            [
                ("d", "*", "b", "p"),
                ("e", "*", "b", "q"),
                ("p", "+", "q", "s"),
                ("s", "-", "c", "f"),
            ],
        ),
    ]
    for index, (pattern, question, steps) in enumerate(specifications):
        m = re.fullmatch(pattern, normalized)
        if not m:
            continue
        fields = m.groupdict()
        if question.format(**fields) != expression:
            continue
        lines = [
            " ".join([fields[left], op, fields[right], "=", fields[result]])
            for left, op, right, result in steps
        ]
        lines.append("FINAL: " + fields["f"])
        return {
            "text": "\n".join(lines),
            "transform": VERSION,
            "pattern_index": index,
            "normalized_native_source": normalized,
            "source_spans": {k: {"literal": v, "span": list(m.span(k))} for k, v in fields.items()},
            "equation_field_mapping": [list(x) for x in steps],
            "arithmetic_computed": False,
            "process_correctness_verified": False,
        }
    return None
