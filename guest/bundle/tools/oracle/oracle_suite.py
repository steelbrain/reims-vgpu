#!/usr/bin/env python3
"""Compares what oracle_suite printed with the recordings of metal2vulkan's conformance suite.

  oracle_suite.py PRINTED RECORDINGS

PRINTED is oracle_suite's output, RECORDINGS the folder of the suite's recordings
(crates/metal2vulkan-conformance/recordings). A line a case and storage mode: how many answers are
Metal's, or each one that is not. Exits 1 where one differs, is missing or is not in the recording,
and where a case has no recording, was begun and did not end, or none ran.
"""
import base64
import json
import os
import sys

# Of a recording's answers, the ones the probe has no line for: the suite's own bookkeeping.
LEFT_OUT = ("case/inputs/", "case/library", "case/notices/")


def recorded(path):
    """The recording's answers by name, each as oracle_suite prints it."""
    answers = {}

    def walk(node, above):
        name = f"{above}/{node['name']}" if above else node["name"]
        value = (node.get("observed") or {}).get("value")
        if value not in (None, "absent") and not name.startswith(LEFT_OUT) and not name.endswith("/run"):
            answers[name.removeprefix("case/")] = printed_as(value)
        for child in node.get("children", []):
            walk(child, name)

    with open(path) as file:
        outcomes = json.load(file)["answers"][0]["outcomes"]
    walk(outcomes[0]["transcript"]["root"], "")
    return answers


def printed_as(value):
    (kind, held), = value.items()
    if kind == "bytes":
        return base64.b64decode(held).hex()
    if kind == "bool":
        return "true" if held else "false"
    if kind == "variant":
        return held["name"]
    return str(held)


def shortened(text):
    return text if len(text) <= 80 else f"{text[:80]}... ({len(text) // 2} bytes)"


def difference(ours, metals):
    """Where two answers part, for bytes with the first byte that differs."""
    if ours is None or metals is None or len(ours) != len(metals) or len(ours) < 16:
        return f"{shortened(ours or 'no line')}, Metal's {shortened(metals or 'not recorded')}"
    parted = [i // 2 for i in range(0, len(ours), 2) if ours[i : i + 2] != metals[i : i + 2]]
    at = parted[0] // 4 * 8
    return (
        f"{len(parted)} of {len(ours) // 2} bytes differ, the first at {parted[0]}: "
        f"{ours[at:at + 8]}, Metal's {metals[at:at + 8]}"
    )


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    begun, ended, answers = [], set(), {}
    with open(sys.argv[1], errors="replace") as file:
        for line in file:
            name, _, value = line.rstrip("\n").partition("=")
            if name == "begins":
                begun.append(value)
            elif name in begun and value == "ran":
                ended.add(name)
            elif begun and name.startswith(begun[-1] + "/"):
                answers[name] = value
    bad = not begun
    for case in begun:
        path = os.path.join(sys.argv[2], case.split(":")[-1] + ".json")
        if not os.path.exists(path):
            print(f"{case}: no recording")
            bad = True
            continue
        metals = recorded(path)
        ours = {
            name.removeprefix(case + "/"): value
            for name, value in answers.items()
            if name.startswith(case + "/")
        }
        wrong = [name for name in {**metals, **ours} if ours.get(name) != metals.get(name)]
        whole = case in ended
        bad |= bool(wrong) or not whole
        end = "" if whole else ", and the case did not end"
        print(f"{case}: {len(metals) - sum(n in metals for n in wrong)} of {len(metals)} answers are Metal's{end}")
        for name in wrong:
            print(f"  {name}: {difference(ours.get(name), metals.get(name))}")
    print("oracle_suite: " + ("DIFFERS" if bad else "every answer is Metal's"))
    sys.exit(bad)


main()
