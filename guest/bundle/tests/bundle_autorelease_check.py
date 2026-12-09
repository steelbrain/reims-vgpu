#!/usr/bin/env python3
"""bundle_autorelease_check.py [--embedded] BINARY...: that the bundle parks no object in its
caller's autorelease pool to read a pointer into it, but strings.

A method whose result points into its receiver's memory is marked returns-inner-pointer (Metal's
-[MTLBuffer contents], NSData's -bytes, NSString's -UTF8String), and ARC keeps a receiver read from
a local variable or a parameter alive for the pointer's use by retaining and autoreleasing it
(objc_retainAutorelease) right before the message: the object then lives until the calling
thread's autorelease pool drains, not until its last reference goes. An app's thread with no pool
of its own drains only as it ends, so a loop there that makes and frees Managed textures, each with
a CPU copy of tens of MiB read so, held every copy until the thread ended. The bundle reads its own
buffers' memory with RgfxBufferContents (src/RgfxBuffer.h), a function, which ARC does not extend,
and other objects' through a variable of precise lifetime (NS_VALID_UNTIL_END_OF_SCOPE), whose
receiver ARC does not extend either.

Which receivers ARC extends is the compiler's choice (one read from an instance variable or a
struct's field it does not), so this reads the built BINARY, each architecture of it, with otool:
each call of objc_retainAutorelease is followed to the next call, and where that call is a message
to the value the call returned, the message must be a string read (STRING_READ, below). A value not sent a message next is no receiver kept for a pointer
(ARC also autoreleases what it stores to an __autoreleasing out-parameter, an NSError ** among
them, the Cocoa convention Metal's own methods keep). A message whose selector this cannot tell
fails too, as does a binary in which it finds no string read at all (otool's listing then is not
the form this reads). With --embedded, each BINARY after it is a kext that carries the bundle
(RgfxGate, guest/prebuilt and guest/prebuilt-arm64e as committed), and the bundle's executable it
embeds is read: so `make test` checks the bundles the guests run, as well as the tree's fresh
builds. Part of `make test`.

With --sources DIR, the bundle's sources in DIR are read too, for the other way ARC parks an object
of the bundle's in its caller's pool: a store to an out-parameter of an object pointer (`T **`,
`id *`) that names no ownership, which ARC takes as __autoreleasing, so each store retains and
autoreleases the object (an encode parked its source's two textures so in the encoding thread's
pool, once a frame). The binary cannot tell such a store from one to an NSError **, the
convention Metal's own methods keep, once the function is inlined, so the sources are read: each
such parameter names __strong where the bundle's own caller takes the object, or __autoreleasing
where Metal's or Cocoa's convention gives it (an override of Metal's), and an NSError ** may leave
it unnamed. A pointee that is const (an input array, which ARC takes as __unsafe_unretained) is
none. It fails too where it finds no NSError ** at all (its patterns then no longer read the
sources).
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

# The string reads, the one family of reads through a pointer whose receiver ARC may keep in the
# caller's pool: a C string of an NSString or NSURL (UTF8String, fileSystemRepresentation, cString,
# lossyCString, cStringUsingEncoding:), which the bundle reads for its logs, paths and C calls, and
# an NSMethodSignature's type encoding (getArgumentTypeAtIndex:, methodReturnType), which it reads
# for a block's arguments: objects of a few bytes, whose reads Foundation marks returns-inner-pointer
# as Metal marks -contents. No buffer's, data's or surface's memory is among them: -contents,
# -bytes, -mutableBytes and the base-address reads each fail.
STRING_READ = re.compile(r"^(UTF8String|fileSystemRepresentation|(lossy)?cString|"
                         r"cStringUsingEncoding:|getArgumentTypeAtIndex:|methodReturnType)$")
# Instructions after the call within which the next call is looked for.
WINDOW = 32

X86_CALLER_SAVED = {"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"}
ARM_CALLER_SAVED = {"x%d" % i for i in range(19)}


def die(message):
    sys.stderr.write("bundle_autorelease_check: " + message + "\n")
    sys.exit(2)


def run(args):
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode != 0:
        die("%s failed: %s" % (" ".join(args), p.stderr.strip()))
    return p.stdout


X86_NAMES = {"eax": "rax", "ebx": "rbx", "ecx": "rcx", "edx": "rdx", "esi": "rsi", "edi": "rdi",
             "ebp": "rbp", "esp": "rsp"}


def loc_x86(operand):
    """A register's 64-bit name (%eax -> rax), a stack slot ('-0x38(%rbp)'), another memory
    operand ('mem'), or None for an immediate."""
    o = operand.strip()
    m = re.fullmatch(r"%([a-z0-9]+)", o)
    if m:
        r = m.group(1)
        if r in X86_NAMES:
            return X86_NAMES[r]
        m2 = re.fullmatch(r"r(\d+)[dwb]", r)
        return "r" + m2.group(1) if m2 else r
    if re.fullmatch(r"-?(0x[0-9a-f]+|\d+)?\(%r[bs]p\)", o):
        return "slot:" + o
    if "(" in o:
        return "mem"
    return None


def loc_arm(operand):
    """A register's 64-bit name (w8 -> x8), a stack slot ('[sp, #0x38]'), another memory operand
    ('mem'), or None."""
    o = operand.strip()
    m = re.fullmatch(r"[xw](\d+)", o)
    if m:
        return "x" + m.group(1)
    if o in ("fp", "x29"):
        return "x29"
    if o in ("lr", "x30"):
        return "x30"
    if re.fullmatch(r"\[(sp|x29|fp)(, #-?(0x[0-9a-f]+|\d+))?\]", o):
        return "slot:" + o.replace("fp", "x29")
    if o.startswith("["):
        return "mem"
    return None


def split_operands(text):
    """Operands split at top-level commas (not those inside brackets or parentheses)."""
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


LINE = re.compile(r"^([0-9a-f]+)\s+(\S+)\s*([^;#]*?)\s*(?:(?:;|##)\s*(.*))?$")


def functions(listing):
    """Each function of an otool -tV listing: (name, [(address, mnemonic, operands, comment)])."""
    name, body = "?", []
    for line in listing.splitlines():
        if not line:
            continue
        if not line[0].isspace() and line.endswith(":") and not re.match(r"^[0-9a-f]+\s", line):
            if body:
                yield name, body
            name, body = line[:-1], []
            continue
        m = LINE.match(line)
        if m:
            body.append((m.group(1), m.group(2), split_operands(m.group(3)), m.group(4) or ""))
    if body:
        yield name, body


CALLS = {"callq", "bl", "blr", "blraa", "blraaz", "blrab", "blrabz"}
ENDS = {"retq", "ret", "retab", "jmp", "jmpq", "b", "br", "braa", "brab", "braaz", "brabz",
        "ud2", "brk"}


class Arch:
    """What the listing's instructions mean for one architecture: where a call's receiver and
    selector go and what a move does."""

    def __init__(self, x86):
        self.x86 = x86
        self.receiver = "rdi" if x86 else "x0"
        self.selector = "rsi" if x86 else "x1"
        self.result = "rax" if x86 else "x0"
        self.clobbered = X86_CALLER_SAVED if x86 else ARM_CALLER_SAVED

    def move(self, mnem, ops):
        """(destination, source) of a plain move of a pointer, each a location, or None."""
        if self.x86:
            if mnem == "movq" and len(ops) == 2:
                return loc_x86(ops[1]), loc_x86(ops[0])
            return None
        if mnem == "mov" and len(ops) == 2:
            return loc_arm(ops[0]), loc_arm(ops[1])
        if mnem in ("ldr", "ldur") and len(ops) == 2:
            return loc_arm(ops[0]), loc_arm(ops[1])
        if mnem in ("str", "stur") and len(ops) == 2:
            return loc_arm(ops[1]), loc_arm(ops[0])
        return None

    def written(self, mnem, ops):
        """The locations an instruction other than a plain move writes (approximately)."""
        if not ops:
            return set()
        if self.x86:
            dst = loc_x86(ops[-1])
            return {dst} if dst else set()
        if mnem in ("stp", "stnp", "str", "stur", "strb", "strh", "stlr"):
            return set()
        if mnem in ("ldp", "ldnp"):
            return {l for l in (loc_arm(ops[0]), loc_arm(ops[1])) if l}
        first = loc_arm(ops[0])
        return {first} if first else set()


def selector_ref(comment):
    m = re.search(r"Objc selector ref: (\S+)", comment)
    return m.group(1) if m else None


def stub_selector(ops, comment):
    """The selector of a call of Metal's selector stub (objc_msgSend$SEL), which otool quotes
    where the name holds a colon."""
    m = re.search(r"_objc_msgSend\$([^\s\"]+)", " ".join(ops) + " " + comment)
    return m.group(1) if m else None


def is_msgsend(ops, comment, held_msgsend, arch):
    """Whether a call is a message send: Metal's selector stubs, objc_msgSend's stub or pointer,
    or a register holding objc_msgSend's address."""
    text = " ".join(ops) + " " + comment
    if "_objc_msgSend" in text or "Objc message:" in text:
        return True
    target = (loc_x86(ops[0].lstrip("*")) if arch.x86 else loc_arm(ops[0])) if ops else None
    return target is not None and target in held_msgsend


def check_function(name, body, arch):
    """(kind, detail) for each objc_retainAutorelease call of a function: 'read' (a string read),
    'other' (no message to the value next), 'fail' (a message of another selector, or one this
    cannot tell)."""
    selmap = {}          # location -> selector it holds
    msgsend = set()      # locations holding objc_msgSend's address
    last_source = {}     # location -> the location its last plain move came from
    results = []
    for i, (addr, mnem, ops, comment) in enumerate(body):
        if mnem in CALLS and comment.strip().endswith("_objc_retainAutorelease"):
            # The value: what the receiver register held at the call (and where that came from),
            # and the call's result.
            held = {arch.result}
            src = last_source.get(arch.receiver)
            if src is not None:
                held.add(src)
            results.append(follow(body[i + 1:i + 1 + WINDOW], held, dict(selmap), set(msgsend),
                                  arch, name, addr))
        # The selectors' and objc_msgSend's locations, in address order.
        mv = arch.move(mnem, ops)
        if mnem in CALLS:
            for r in arch.clobbered:
                selmap.pop(r, None)
                msgsend.discard(r)
                last_source.pop(r, None)
            continue
        if mv is not None and mv[0] is not None:
            dst, src = mv
            ref = selector_ref(comment)
            if ref is not None:
                selmap[dst] = ref
            elif src in selmap:
                selmap[dst] = selmap[src]
            else:
                selmap.pop(dst, None)
            if "_objc_msgSend" in comment or src in msgsend:
                msgsend.add(dst)
            else:
                msgsend.discard(dst)
            last_source[dst] = src
            continue
        if not arch.x86 and mnem == "adrp":
            continue  # the page of a selector reference, which the ldr after names
        for w in arch.written(mnem, ops):
            selmap.pop(w, None)
            msgsend.discard(w)
            last_source.pop(w, None)
    return results


def follow(window, held, selmap, msgsend, arch, name, addr):
    """What the value objc_retainAutorelease returned at `addr`, in the locations `held`, is used
    for over the instructions of `window`."""
    for a, mnem, ops, comment in window:
        if mnem in CALLS:
            if not is_msgsend(ops, comment, msgsend, arch) or arch.receiver not in held:
                return ("other", None)
            sel = stub_selector(ops, comment) or selmap.get(arch.selector)
            if sel is None:
                return ("fail", "%s at 0x%s: sends a message this cannot tell to the object it "
                                "parked in the caller's autorelease pool (0x%s %s %s)"
                        % (name, addr, a, mnem, " ".join(ops)))
            if STRING_READ.match(sel):
                return ("read", sel)
            return ("fail", "%s at 0x%s: sends -%s to the object it parked in the caller's "
                            "autorelease pool" % (name, addr, sel))
        if mnem in ENDS:
            return ("other", None)
        mv = arch.move(mnem, ops)
        if mv is not None and mv[0] is not None:
            dst, src = mv
            ref = selector_ref(comment)
            if ref is not None:
                selmap[dst] = ref
            elif src in selmap:
                selmap[dst] = selmap[src]
            else:
                selmap.pop(dst, None)
            if "_objc_msgSend" in comment or src in msgsend:
                msgsend.add(dst)
            else:
                msgsend.discard(dst)
            if src in held and dst != "mem":
                held.add(dst)
            else:
                held.discard(dst)
            continue
        if not arch.x86 and mnem == "adrp":
            continue
        for w in arch.written(mnem, ops):
            selmap.pop(w, None)
            msgsend.discard(w)
            held.discard(w)
    return ("other", None)


def check(binary, arch_name):
    listing = run(["otool", "-arch", arch_name, "-tV", binary])
    arch = Arch(arch_name.startswith("x86_64"))
    fails, reads, others = [], 0, 0
    for name, body in functions(listing):
        for kind, detail in check_function(name, body, arch):
            if kind == "read":
                reads += 1
            elif kind == "other":
                others += 1
            else:
                fails.append(detail)
    if reads == 0:
        fails.append("no string read found: otool's listing is not the form this check reads")
    return fails, reads, others


MH64 = b"\xcf\xfa\xed\xfe"
FAT = b"\xca\xfe\xba\xbe"


def macho_size(data, off):
    """The bytes of the Mach-O (thin 64-bit or fat) at `off` of `data`: its segments' and code
    signature's end, or 0 for none that reads whole."""
    try:
        if data[off:off + 4] == FAT:
            n = struct.unpack(">I", data[off + 4:off + 8])[0]
            if n == 0 or n > 8:
                return 0
            end = 0
            for i in range(n):
                _, _, offset, size, _ = struct.unpack(">IIIII", data[off + 8 + 20 * i:off + 28 + 20 * i])
                end = max(end, offset + size)
            return end
        if data[off:off + 4] == MH64:
            ncmds = struct.unpack("<I", data[off + 16:off + 20])[0]
            p, end = off + 32, 0
            for _ in range(ncmds):
                cmd, size = struct.unpack("<II", data[p:p + 8])
                if cmd == 0x19:  # LC_SEGMENT_64
                    fileoff, filesize = struct.unpack("<QQ", data[p + 40:p + 56])
                    end = max(end, fileoff + filesize)
                elif cmd == 0x1d:  # LC_CODE_SIGNATURE
                    dataoff, datasize = struct.unpack("<II", data[p + 8:p + 16])
                    end = max(end, dataoff + datasize)
                p += size
            return end
    except struct.error:
        return 0
    return 0


def embedded(kext, scratch):
    """The Mach-O files a kext's executable carries past its own (RgfxGate's payload: the bundle's
    executable, tools/pack-payload.py), each written to `scratch`."""
    data = open(kext, "rb").read()
    out, pos = [], 1
    while True:
        found = [i for i in (data.find(MH64, pos), data.find(FAT, pos)) if i >= 0]
        if not found:
            break
        off = min(found)
        size = macho_size(data, off)
        if size > 4096 and off + size <= len(data):
            path = os.path.join(scratch, "embedded-%d" % len(os.listdir(scratch)))
            with open(path, "wb") as f:
                f.write(data[off:off + size])
            out.append(path)
            pos = off + size
        else:
            pos = off + 4
    if not out:
        die("%s carries no Mach-O past its own" % kext)
    return out


# Out-parameters of an object pointer in the sources (--sources): an ObjC object pointer type, `id`
# or `id<...>` or a class's pointer, with its qualifiers, then a second `*` with its own, then the
# parameter's name, if any, and the `,` or `)` after it.
OWNERSHIP = r"(?:__strong|__weak|__autoreleasing|__unsafe_unretained)"
QUALIFIER = r"(?:const|volatile|_Nullable|_Nonnull|_Null_unspecified|__kindof|nullable|nonnull)"
OUT_PARAM = re.compile(
    r"(?P<pre>(?:(?:%(o)s|%(q)s)\s+)*)"
    r"(?:(?P<id>\bid\b(?:\s*<[^<>(){};]*>)?)|(?P<cls>\b[A-Z][A-Za-z0-9_]*)\b(?:\s*<[^(){};]*?>)?\s*\*)"
    r"(?P<mid>(?:\s*(?:%(o)s|%(q)s)\b)*)\s*\*"
    r"(?:\s*(?:%(q)s)\b)*\s*(?P<name>[A-Za-z_]\w*)?\s*[,)]" % {"o": OWNERSHIP, "q": QUALIFIER})
# The Apple frameworks' class prefixes the bundle's sources use; the bundle's own classes are read
# from their @interface and @class lines.
APPLE_CLASS = re.compile(r"^(NS|MTL|CA|MTK|CI|AV)[A-Z]")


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


def check_sources(directory):
    """(fails, conventions): each out-parameter of an object pointer in the sources of `directory`
    that names no ownership, but an NSError **, and the count of NSError ** ones."""
    paths = sorted(os.path.join(directory, f) for f in os.listdir(directory)
                   if f.endswith((".h", ".hpp", ".m", ".mm")))
    texts = {p: without_comments(open(p, encoding="utf-8", errors="replace").read()) for p in paths}
    classes = set()
    for text in texts.values():
        classes.update(re.findall(r"@interface\s+([A-Za-z_]\w*)", text))
        for names in re.findall(r"@class\s+([^;]+);", text):
            classes.update(n.strip() for n in names.split(","))
    fails, conventions = [], 0
    for path, text in texts.items():
        for m in OUT_PARAM.finditer(text):
            cls = m.group("cls")
            if cls is not None and not (APPLE_CLASS.match(cls) or cls in classes):
                continue  # a C or C++ type's
            if cls == "NSError":
                conventions += 1
                continue
            pre, mid = m.group("pre"), m.group("mid")
            if re.search(OWNERSHIP, pre + " " + mid):
                continue
            if re.search(r"\bconst\b", mid) or (cls is None and re.search(r"\bconst\b", pre)):
                continue  # a const pointee: an input array, which ARC does not store to
            line = text.count("\n", 0, m.start("id") if cls is None else m.start("cls")) + 1
            what = (m.group("id") or cls + " *").strip()
            fails.append("%s:%d: out-parameter %s of %s * names no ownership: ARC parks each object "
                         "stored to it in the caller's autorelease pool"
                         % (path, line, m.group("name") or "(unnamed)", what))
    return fails, conventions


def main():
    args = sys.argv[1:]
    if not args:
        die("usage: bundle_autorelease_check.py [--sources DIR] [--embedded] BINARY...")
    binaries, sources = [], []
    scratch = tempfile.mkdtemp(prefix="bundle_autorelease_check.")
    kexts = False
    it = iter(args)
    for a in it:
        if a == "--sources":
            d = next(it, None)
            if d is None or not os.path.isdir(d):
                die("--sources takes a directory")
            sources.append(d)
        elif a == "--embedded":
            kexts = True
        elif kexts:
            binaries += [(p, "%s's bundle" % a) for p in embedded(a, scratch)]
        else:
            binaries.append((a, a))
    try:
        binaries_failed = check_all(binaries)
    finally:
        for name in os.listdir(scratch):
            os.unlink(os.path.join(scratch, name))
        os.rmdir(scratch)
    failed = binaries_failed
    for d in sources:
        fails, conventions = check_sources(d)
        if conventions == 0:
            fails.append("no NSError ** out-parameter found: the patterns no longer read the sources")
        if fails:
            failed = True
            print("bundle_autorelease_check: FAIL: %s: %d out-parameters of objects that ARC "
                  "autoreleases into:" % (d, len(fails)))
            for f in fails:
                print("bundle_autorelease_check:   " + f)
            print("bundle_autorelease_check: name __strong where the bundle's own caller takes the "
                  "object, or __autoreleasing where Metal's or Cocoa's convention gives it")
        else:
            print("bundle_autorelease_check: %s: every out-parameter of an object names its "
                  "ownership (%d NSError ** ones, Cocoa's convention)" % (d, conventions))
    if binaries_failed:
        print("bundle_autorelease_check: read the bundle's buffers with RgfxBufferContents "
              "(src/RgfxBuffer.h), and another object through a variable of precise lifetime "
              "(NS_VALID_UNTIL_END_OF_SCOPE)")
    if failed:
        sys.exit(1)


def check_all(binaries):
    failed = False
    for binary, label in binaries:
        for arch_name in run(["lipo", "-archs", binary]).split():
            fails, reads, others = check(binary, arch_name)
            if fails:
                failed = True
                print("bundle_autorelease_check: FAIL: %s (%s): %d objects parked in the caller's "
                      "autorelease pool for a pointer into them:" % (label, arch_name, len(fails)))
                for f in fails:
                    print("bundle_autorelease_check:   " + f)
            else:
                print("bundle_autorelease_check: %s (%s): no object parked in the caller's "
                      "autorelease pool for a pointer but %d string reads (%d other "
                      "autoreleases: values stored, not read through)"
                      % (label, arch_name, reads, others))
    return failed


main()
