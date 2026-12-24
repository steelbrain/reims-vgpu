#!/usr/bin/env python3
"""Checks ../../../tools/kc-signing.py on two kexts of SignChild.cpp and the kernel of kernel.txt.

    python3 -I -B signing_test.py RIGHT WRONG

RIGHT is the kext built from the right declaration of its parents, which the tool passes, and WRONG
the one of the declaration with three mistakes, each of which it must name, and nothing else. Their
numbers are clang's; kernel.txt's are written down. The sizes are checked by the compiler, on what
the tool prints for it.
"""

from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TOOL = HERE.parents[2] / "tools/kc-signing.py"
KERNEL = (HERE / "kernel.txt").read_text()
checks = 0


def run(table, kext, *options):
    """The tool's exit code and all it printed."""
    with tempfile.TemporaryDirectory(prefix="signing-test.") as tmp:
        path = Path(tmp) / "kernel.txt"
        path.write_text(table)
        out = subprocess.run([sys.executable, "-I", "-B", str(TOOL), *options, str(path), kext], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, check=False)
        return out.returncode, out.stdout.replace(tmp, "TMP")


def check(what, table, kext, code, *lines):
    """The tool ends with `code`, and its lines but the kernel's are these."""
    global checks
    checks += 1
    got, out = run(table, kext)
    said = [line for line in out.splitlines() if line != "kc-signing: Sign Kernel Version 1.0.0"]
    if (got, said) != (code, list(lines)):
        want = "\n".join(lines)
        raise SystemExit(f"FAILED: {what}: exit {got}, not {code}, or other lines:\n{out}\nwant:\n{want}")


def compiled(what, source, wrong, *errors):
    """The compiler's errors on `source` behind the family's header are of these lines alone."""
    global checks
    checks += 1
    out = subprocess.run(["xcrun", "clang++", "-std=c++17", "-fsyntax-only", *(["-DSIGN_WRONG"] if wrong else []),
                          "-include", str(HERE / "SignFamily.hpp"), "-x", "c++", "-"], input=source,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False).stdout
    said = [line.split("error: ")[1] for line in out.splitlines() if "error: " in line]
    if len(said) != len(errors) or not all(want in line for want, line in zip(errors, said)):
        raise SystemExit(f"FAILED: {what}: other errors than {errors}:\n{out}")


def changed(old, new):
    """The kernel's table with one passage changed."""
    assert KERNEL.count(old) == 1, old
    return KERNEL.replace(old, new)


def main(right, wrong):
    head = "SignChild, on SignParent's 7 slots:"
    ok = f"kc-signing: ok: {head} each signed as the kernel calls it"
    one = f"kc-signing: FAILED: {head} 1 not as the kernel calls them"
    check("the right declaration", KERNEL, right, 0, ok)
    check("the wrong one", KERNEL, wrong, 1,
          f"kc-signing: FAILED: {head} 3 not as the kernel calls them",
          "  slot 4 __ZN8SignRoot4lateEv: the kernel's debe, as SignRoot declares it; the kext's 11ab",
          "  slot 5 __ZN10SignParent6settleEv: the kernel's 05b9, as SignMiddle declares it; "
          "the kext's 7e59, as SignParent declares it",
          "  slot 6 __ZN9SignChild6answerEj: the kernel's 4de3; the kext's 3435, as SignParent declares it")

    # A slot that one side lacks.
    last = "slot 6 ia 1 4de3 ___cxa_pure_virtual\n"
    check("a kernel's class with a slot less",
          changed("SignMiddle 7 24\n", "SignMiddle 6 24\n").replace(last, ""), right, 1,
          one.replace("7 slots", "6 slots"),
          "  slot 6 __ZN9SignChild6answerEm: the kernel's SignParent has no such slot")
    check("a kernel's class with a slot more",
          changed("SignMiddle 7 24\n", "SignMiddle 8 24\n") + "slot 7 ia 1 0001 __ZN10SignParent4moreEv\n", right, 1,
          one.replace("7 slots", "8 slots"),
          "  slot 7 __ZN10SignParent4moreEv: the kext's declaration has no such slot")
    # The key and the address are part of a signature.
    check("another key", changed("slot 6 ia 1", "slot 6 ib 0"), right, 1, one,
          "  slot 6 __ZN9SignChild6answerEm: the kernel's 4de3, as SignParent declares it (key ib, address 0); "
          "the kext's 4de3, as SignParent declares it")

    # The sizes, of every class the kext's derives from.
    code, asserts = run(KERNEL, right, "--sizes")
    assert code == 0 and asserts.count("static_assert(") == 3, asserts
    compiled("the right declaration's sizes", asserts, False)
    compiled("the wrong one's", asserts, True, "the kernel's SignMiddle has another size")
    code, asserts = run(changed("SignMiddle SignRoot 6 16", "SignMiddle SignRoot 6"), right, "--sizes")
    assert code == 0 and "// SignMiddle: no size in the table\n" in asserts, asserts
    compiled("a class with no size", asserts, True)
    bare = KERNEL.replace(" 5 8\n", " 5\n").replace(" 6 16\n", " 6\n").replace(" 7 24\n", " 7\n")
    code, said = run(bare, right, "--sizes")
    assert (code, said) == (1, "kc-signing: the table gives no class's size\n"), said
    check("a table with no size", bare, right, 0, ok)

    # A table that is not whole says so, and passes nothing.
    check("no such class", KERNEL.replace("SignParent", "SignOther"), right, 1,
          "kc-signing: the table has no SignParent")
    check("a parent that is missing", changed("class SignMiddle SignRoot", "class SignMiddle SignBase"), right, 1,
          "kc-signing: the table has no SignBase, a parent of SignMiddle")
    check("a table cut off", KERNEL.replace(last, ""), right, 1,
          "kc-signing: TMP/kernel.txt: ends after 6 of its last class's 7 slots")
    check("a slot left out", changed("slot 5 ia 1 05b9 __ZN10SignMiddle6settleEv\n", ""), right, 1,
          "kc-signing: TMP/kernel.txt:19: the class before has 5 of its 6 slots")
    print(f"signing_test: OK ({checks} checks)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
