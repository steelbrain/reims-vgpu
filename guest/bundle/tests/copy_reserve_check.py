#!/usr/bin/env python3
"""copy_reserve_check.py SRC: that each Metal device makes one copy reserve, once, as it starts.

The copy reserve (RgfxCopyReserve, src/RgfxUploads.h) is 64 KiB of the device region and a buffer
over it that the host imports, made as the device starts: one per RgfxMetalDevice, which is one
kext context, one a process. The host counts each (rt-made-region), and a boot's count is bounded
by its Metal processes, so a second make (a re-init, one a queue, one in a loop or at need) changes
what the host counts. No bundle test makes a whole device (its init needs the kext), so this reads
the sources in SRC, their comments and literals blanked:
  - outside RgfxUploads.h and RgfxUploads.mm, which define it, a RgfxCopyReserve is made in one
    place alone;
  - `_copyReserve` is set in one place alone (assigned, reset, swapped or its address taken), and
    that place is the make, a statement of its own;
  - the statement lies in RgfxMetalDevice.mm's -initWithAcceleratorPort:, at the top level of its
    body: no loop, condition or block around it;
  - nothing sends -initWithAcceleratorPort: but the init's own call to super.
Prints one line, or a FAIL line for each place, and exits 1 on any. Part of `make test`.
"""
import os
import re
import sys

MAKES = re.compile(r"make_(?:unique|shared)\s*<\s*RgfxCopyReserve\s*>|\bnew\s+RgfxCopyReserve\b|"
                   r"(?<![:~\w])RgfxCopyReserve\s+[A-Za-z_]\w*\s*[({]|"
                   r"(?<![:~\w])(?<!class )(?<!struct )RgfxCopyReserve\s*[({]")
SETS = re.compile(r"\b_copyReserve\s*=(?!=)|\b_copyReserve\s*(?:\.|->)\s*(?:reset|swap)\s*\(|"
                  r"\bswap\s*\(\s*_copyReserve\b|&\s*_copyReserve\b")
INIT_SENDS = re.compile(r"initWithAcceleratorPort\s*:")
DEFINES = ("RgfxUploads.h", "RgfxUploads.mm")


def without_comments(text):
    """`text` with its comments and its string and character literals blanked, newlines kept."""
    out, i, n = [], 0, len(text)
    while i < n:
        two = text[i:i + 2]
        if two == "//":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif two == "/*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif text[i] in "\"'":
            q, j = text[i], i + 1
            while j < n and text[j] != q and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            if j < n and text[j] == q:
                j += 1
                out.append(q + " " * (j - i - 2) + q)
            else:
                out.append(" " * (j - i))  # no closing quote on its line: the newline stays
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def init_body(text):
    """(open, close): the offsets of the braces of -initWithAcceleratorPort:'s definition in
    `text`, or None."""
    m = re.search(r"^-\s*\([^)]*\)\s*initWithAcceleratorPort\s*:[^;{]*\{", text, re.M)
    if m is None:
        return None
    start = m.end() - 1
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return start, i
    return None


def check(src):
    paths = sorted(os.path.join(src, f) for f in os.listdir(src)
                   if f.endswith((".h", ".hpp", ".m", ".mm", ".cpp")))
    texts = {p: without_comments(open(p, encoding="utf-8", errors="replace").read()) for p in paths}
    fails, makes, sets = [], [], []
    for path, text in texts.items():
        name = os.path.basename(path)
        if name not in DEFINES:
            makes += [(path, m.start()) for m in MAKES.finditer(text)]
        sets += [(path, m.start()) for m in SETS.finditer(text)]
        for m in INIT_SENDS.finditer(text):
            line_start = text.rfind("\n", 0, m.start()) + 1
            before = text[line_start:m.start()]
            if re.match(r"^\s*[-+]\s*\(", before):
                continue  # its declaration or definition
            if re.search(r"\[\s*super\s+$", before):
                continue  # the init's own call to super
            fails.append("%s:%d: sends -initWithAcceleratorPort: (a re-init makes a second reserve)"
                         % (path, line_of(text, m.start())))
    for path, pos in makes[1:]:
        fails.append("%s:%d: a second RgfxCopyReserve made" % (path, line_of(texts[path], pos)))
    for path, pos in sets[1:]:
        fails.append("%s:%d: _copyReserve set a second time" % (path, line_of(texts[path], pos)))
    if not makes:
        fails.append("%s: no RgfxCopyReserve made: the device makes no copy reserve" % src)
        return fails, None
    if not sets:
        fails.append("%s: _copyReserve set nowhere" % src)
        return fails, None
    (mpath, mpos), (spath, spos) = makes[0], sets[0]
    where = "%s:%d" % (mpath, line_of(texts[mpath], mpos))
    text = texts[spath]
    end = text.find(";", spos)
    if mpath != spath or not spos < mpos < end:
        fails.append("%s: the RgfxCopyReserve made is not the one _copyReserve is set to (%s:%d)"
                     % (where, spath, line_of(text, spos)))
        return fails, where
    if os.path.basename(spath) != "RgfxMetalDevice.mm":
        fails.append("%s: the reserve is made outside RgfxMetalDevice.mm" % where)
        return fails, where
    body = init_body(text)
    if body is None:
        fails.append("%s: no -initWithAcceleratorPort: definition found" % spath)
        return fails, where
    open_, close = body
    if not open_ < spos < close:
        fails.append("%s: the reserve is made outside -initWithAcceleratorPort:" % where)
        return fails, where
    inner = text[open_ + 1:spos]
    if inner.count("{") != inner.count("}"):
        fails.append("%s: the reserve is made inside a block, loop or condition of the init" % where)
    lead = text[max(text.rfind(";", 0, spos), text.rfind("{", 0, spos), text.rfind("}", 0, spos)) + 1:spos]
    if lead.strip():
        fails.append("%s: the reserve's make is not a statement of its own (%s)" % (where, lead.strip()))
    return fails, where


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.stderr.write("usage: copy_reserve_check.py SRC\n")
        sys.exit(2)
    fails, where = check(sys.argv[1])
    if fails:
        for f in fails:
            print("copy_reserve_check: FAIL: " + f)
        sys.exit(1)
    print("copy_reserve_check: %s: one copy reserve, made once at the top level of "
          "-[RgfxMetalDevice initWithAcceleratorPort:] (%s)" % (sys.argv[1], where))


main()
