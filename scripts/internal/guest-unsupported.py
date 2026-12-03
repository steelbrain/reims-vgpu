#!/usr/bin/env python3
# guest-unsupported.py [--expected FILE] [--label NAME] GUESTLOG...: the guest-side refusal gate. The guest bundle
# answers some calls itself (nil, NO or an error) and logs each as "RGFX: unsupported: -[Class selector]: why"; such an
# answer never reaches the host's degradation counts, so a run can show a refused feature (a window left blank) while
# every host count reads clean. This reads those lines from the guest logs and checks each selector against
# guest-unsupported-expected.tsv beside it:
#   selector<TAB>status<TAB>last-seen<TAB>tree<TAB>note
# status: deliberate (green), open (green, listed as KNOWN OPEN with its note), fixed (red: the answer came back).
# A selector the list does not name is red. Prints UNSUPPORTED_OK / UNSUPPORTED_RED (exit 0 / 1), or UNSUPPORTED_NOLOG
# (exit 0) where no guest log was collected.
import argparse, collections, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument('--expected', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'guest-unsupported-expected.tsv'))
ap.add_argument('--label', default='run')
ap.add_argument('logs', nargs='+')
a = ap.parse_args()

exp = {}
for line in open(a.expected, errors='replace'):
    if not line.strip() or line.startswith('#'):
        continue
    c = line.rstrip('\n').split('\t')
    exp[c[0]] = (c[1] if len(c) > 1 else 'open', c[4] if len(c) > 4 else '')

seen, procs, nlogs = collections.Counter(), collections.defaultdict(set), 0
pat = re.compile(r'RGFX: unsupported: (-\[\S+ [^\]]+\]|\+\[\S+ [^\]]+\]|\S+)')
proc = re.compile(r'\s([A-Za-z0-9_.-]+)\[\d+:')
for p in a.logs:
    if not os.path.exists(p):
        continue
    nlogs += 1
    for line in open(p, errors='replace'):
        m = pat.search(line)
        if not m:
            continue
        seen[m.group(1)] += 1
        pm = proc.search(line)
        if pm:
            procs[m.group(1)].add(pm.group(1))

if nlogs == 0:
    print(f'UNSUPPORTED_NOLOG {a.label}: no guest log to read')
    sys.exit(0)
red, known, ok = [], [], []
for sel, n in sorted(seen.items()):
    who = ','.join(sorted(procs[sel])) or '?'
    st, note = exp.get(sel, ('unexpected', ''))
    item = f'{sel} {n} ({who})'
    if st == 'deliberate':
        ok.append(item)
    elif st == 'open':
        known.append(f'{item} [{note}]')
    else:
        red.append(item + (' (listed as fixed: the answer came back)' if st == 'fixed' else ''))
print(f'UNSUPPORTED {a.label}: {sum(seen.values())} lines, {len(seen)} selectors in {nlogs} guest log(s)')
for k in known:
    print(f'UNSUPPORTED {a.label}: KNOWN OPEN {k}')
if ok:
    print(f'UNSUPPORTED {a.label}: deliberate: ' + ', '.join(ok))
if red:
    print(f'UNSUPPORTED_RED {a.label}: unexpected ' + ', '.join(red))
    sys.exit(1)
print(f'UNSUPPORTED_OK {a.label}: {len(seen)} selectors, all expected; {len(known)} known open')
