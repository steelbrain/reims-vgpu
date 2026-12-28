#!/usr/bin/env python3
"""divisors.py DIRECTORY...: every whole-number division and remainder in the C and C++ sources of the
kexts there has a divisor that can't be 0. On x86-64 a division by 0 is a guest's kernel panic, and one
whose divisor comes from the host, a guest's program or the time between two events can meet it on one
machine in a thousand, long after its tests passed. An arm64 Mac, where the tests run, answers 0 instead.

A divisor passes that is

- a number or a constant (kName, RGFX_NAME, sizeof, a parameter of a template);
- asked about in the same expression: `n ? a / n : 0`;
- named in a comment in the block that divides by it, or in one around that, as it is written there,
  each in backquotes and on one line:

      // Not 0: `page`, refused above, and `runs[i]`, 1 at least.

rgfxQuotient (RgfxQuotient.hpp) divides by one that can be 0. Part of `make test`."""
from pathlib import Path
import re
import sys

SKIPPED = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])+\'|//[^\n]*|/\*.*?\*/', re.S)
MARK = re.compile(r"// Not 0: (.*)")
CONSTANT = re.compile(r"\d|k[A-Z]\w*$|[A-Z][A-Z0-9_]+$|sizeof\b")
CAST = re.compile(r"(?:static_cast<[^<>]+>|u?int\d+_t)(\(.*\))$", re.S)
WORD = re.compile(r"[A-Za-z_][\w:]*(?:<[\w ]+>)?")


def blanked(text):
    """`text` with its comments and what its strings hold as spaces, every place in it kept."""
    return SKIPPED.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def closed(code, at):
    """Past the bracket that closes the one at `at`."""
    depth = 0
    for i in range(at, len(code)):
        depth += code[i] in "([{"
        depth -= code[i] in ")]}"
        if not depth:
            return i + 1
    raise ValueError("a bracket is not closed")


def operand(code, at):
    """The operand that begins at `at`."""
    end = at
    if code[at] in "(":
        end = closed(code, at)
    elif found := re.compile(r"\d[\w.']*").match(code, at) or WORD.match(code, at):
        end = found.end()
    while end < len(code):
        if code[end] in "([":
            end = closed(code, end)
        elif found := re.compile(r"(?:\.|->)\w+").match(code, end):
            end = found.end()
        else:
            break
    return code[at:end]


def squeezed(text):
    return re.sub(r"\s+", "", text)


def bare(divisor):
    """`divisor` without the casts and brackets around it."""
    while True:
        inner = CAST.match(divisor)
        whole = inner[1] if inner else divisor
        if not (whole.startswith("(") and closed(whole, 0) == len(whole)):
            return divisor
        divisor = whole[1:-1].strip()


def product_of_constants(divisor):
    parts = re.split(r"\s*[-*+]\s*", divisor)
    return all(CONSTANT.match(p.strip("() ")) for p in parts)


def findings(text):
    """Each (line, divisor) of `text` that nothing says is not 0."""
    code = blanked(text)
    templates = set(re.findall(r"\b(?:u?int\d+_t|size_t) ([A-Z]\w*)(?= *[,>=])", code))
    marks = {m.start(): [squeezed(n) for n in re.findall(r"`([^`]+)`", m[1])]
             for m in MARK.finditer(text)}
    said, found = [set()], []
    for i, c in enumerate(code):
        if i in marks:
            said[-1].update(marks[i])
        if c == "{":
            said.append(set())
        elif c == "}" and len(said) > 1:
            said.pop()
        elif c in "/%":
            if code[code.rfind("\n", 0, i) + 1:i].lstrip().startswith("#"):
                continue
            at = i + 1 + (code[i + 1] == "=")
            at += len(code[at:]) - len(code[at:].lstrip())
            divisor = operand(code, at)
            name = squeezed(bare(divisor))
            begin = max(code.rfind(b, 0, i) for b in ";{}")
            asked = re.search(rf"(?<![\w.>]){re.escape(name)}\s*\?", code[begin + 1:i])
            if (product_of_constants(bare(divisor)) or name in templates or asked
                    or any(name in s or squeezed(divisor) in s for s in said)):
                continue
            found.append((code.count("\n", 0, i) + 1, divisor))
    return found


def check_itself():
    """What it is for is found, and what is right is not."""
    for wrong in ["a / b", "a % b", "a /= b", "a / (b - c)", "a / static_cast<int64_t>(b)", "a /\n\tb.c[1]",
                  "x ? a / b : 0", "a / b; // Not 0: `c`, asked.", "{ // Not 0: `b`, here.\n } a / b"]:
        assert findings(f"void f() {{ {wrong}; }}"), wrong
    for right in ["a / 2", "a / kPace", "a / (2 * kPace)", "a / RGFX_X", "a / sizeof(b)", "return b ? a / b : 0",
                  "// Not 0: `b`, asked.\n a / b", "// Not 0: `b`, asked, and `c.d`, too.\n { a / b; a % c.d; }",
                  "x = \"a/b\"; // a/b", "rgfxQuotient(a, b)"]:
        assert not findings(f"void f() {{ {right}; }}"), right
    assert not findings("template <uint32_t Sets> void f() { a % Sets; }\n#include <a/b>")


def main(directories):
    check_itself()
    read, wrong = 0, 0
    for directory in directories:
        for file in sorted(Path(directory).rglob("*")):
            if file.name.startswith("._") or file.suffix not in (".c", ".cpp", ".h", ".hpp"):
                continue
            read += 1
            if file.name == "RgfxQuotient.hpp":
                continue
            for line, divisor in findings(file.read_text()):
                wrong += 1
                print(f"{file}:{line}: nothing says that `{divisor}` is not 0", file=sys.stderr)
    assert read, "no sources"
    if wrong:
        sys.exit("divisors.py: ask for each before it divides, or say in a comment why it is not 0 "
                 "(its own first lines say how)")


if __name__ == "__main__":
    main(sys.argv[1:])
