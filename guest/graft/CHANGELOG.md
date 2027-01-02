# Changelog

Each release of Graft, newest first. A version is the kext's
`CFBundleVersion`. Graft declares `OSBundleCompatibleVersion` 0.1.0, so a kext
that lists `ai.aneesiqbal.graft` 0.1.0 in its `OSBundleLibraries` loads with
each later release that keeps it.

## 0.5.1

**Upgrading**

- No consumer or client needs a rebuild. To override `get_displayed_surface`, a
  synthesized display declares it against this release's SDK. The kexts do not
  change, and Graft still declares `OSBundleCompatibleVersion` 0.1.0.
- The arm64 boot firmware hands over nothing new.

**The SDK**

- The `IOMobileFramebufferLegacy` stand-in declares `get_displayed_surface`, so
  a synthesized display can override it. WindowServer asks a display, as it
  starts, for the surface the display shows. The live class answers with the
  surface of its last swap, and so with none at a boot, and WindowServer then
  begins in a mode that can have another scale than the display's own: on a
  display that is not HiDPI, the boot logo was twice as large for some seconds.
  A display that answers with its boot picture keeps the logo's size. The
  method's symbol is the same on macOS 14.6.1 to 27.3.1.

## 0.5.0

**Upgrading**

- Rebuild every bound consumer with this release's SDK. The manifest format is
  now version 6 for x86-64 and version 7 for arm64e, and Graft reads no other.
  It refuses a consumer built with an earlier SDK by naming its version.
- An owned client needs no rebuild. `Graft.h` is unchanged, and Graft still
  declares `OSBundleCompatibleVersion` 0.1.0.
- The arm64 boot firmware hands over nothing new.

**Binding**

- A class in `graft.json` can name a `sibling`, a concrete Apple subclass of
  it. Every pure slot of a class holds one stub, so a release that reordered a
  class's pure methods at the same size and slot count would have bound, and
  the consumer's methods would have answered each other's calls. With a
  sibling, Graft checks at bind that the sibling has the consumer's method in
  each such slot, and refuses the consumer by class, slot and method when it
  does not. A class that names none binds as before
  ([docs/manifest.md](docs/manifest.md#siblings)).

## 0.4.1

**Upgrading**

- An arm64 synthesized display rebuilds against this release's SDK to bind on
  macOS 27.3. A display built against an earlier SDK still binds where it did
  before, and Graft refuses it by name on 27.3. The kexts do not change, and
  Graft still declares `OSBundleCompatibleVersion` 0.1.0.
- The arm64 boot firmware hands over nothing new.

**The SDK**

- The `IOMobileFramebufferLegacy` stand-in reserves twice the room for the live
  class's fields. On macOS 27.3 the live class outgrew the old reserve, so Graft
  refused a synthesized display's bind by name, as it does wherever the live
  class is larger than the reserve. The reserve now covers 27.3 with room for
  several releases of growth. Every other count and table Graft checks at bind
  is unchanged from macOS 27.2.1, and the stand-in's symbols are the same on
  macOS 13.6 to 27.3.

## 0.4.0

**Upgrading**

- No consumer or client needs a rebuild, and no existing route or override
  changes. Graft still declares `OSBundleCompatibleVersion` 0.1.0, and `Graft.h`
  and the manifest format are unchanged. To route `policy_syscall`, a client
  names it in a route symbol, such as `Sandbox:policy_syscall`; to override
  `set_block`, a synthesized display declares it against this release's SDK.
- The arm64 boot firmware hands over nothing new.

**The kext**

- On arm64e, a client can route a MAC policy's `policy_syscall` beside the three
  admission operations. It is the policy's `mac_syscall(2)` entry, so a client
  can answer or observe the queries a policy serves through it, such as a
  rootless-trust query, and pass every other call to the policy. Unlike the
  admission hooks, whose arguments are kernel objects, its argument is a
  user-space address, so a replacement copies the argument in and the answer out
  from the calling task. Graft routes it by the same ABI rule as the other
  operations, deriving its slot and discriminator from `mpo_policy_syscall_t` in
  the public `security/mac_policy.h`. x86-64 is unchanged.

**The SDK**

- The `IOMobileFramebufferLegacy` stand-in declares `set_block`, so a
  synthesized display can override it. A display's user client passes it the
  block calls its clients make, such as the ICC curves and colour matrices
  WindowServer sets for a colour profile, Night Shift and True Tone. The live
  class's own `set_block` answers them unsupported. Its symbol is the same on
  macOS 13.6 to 27.2.1, and Graft places the override on its live slot as it
  does each other method's.

## 0.3.1

**Upgrading**

- No consumer or client needs a rebuild. The manifest format, `Graft.h` and the
  SDK are unchanged, and Graft still declares `OSBundleCompatibleVersion` 0.1.0.
- The arm64 boot firmware hands over nothing new.

**The kext**

- On x86-64, a bound consumer whose call cannot reach its import now binds. A
  call's 32-bit displacement reaches 2 GiB either way, and in a recovery image
  booted through OpenCore a provider family's collection was loaded farther than
  that from the Boot collection, so Graft refused the consumer with `branch out
  of range`. Graft now writes such a call to a branch island, an absolute jump
  to the import in a pool of 256 in Graft's own `__TEXT`, beside the consumer,
  and logs each import whose calls take one. A call in reach is written as
  before. arm64e, which has no branch sites, is unchanged.

## 0.3.0

**Upgrading**

- An owned client needs no change to keep routing AMFI's operations, and no
  rebuild. `Graft.h` is unchanged, and Graft still declares
  `OSBundleCompatibleVersion` 0.1.0. To route a second policy, add a route whose
  symbol names it, such as `Sandbox:file_check_mmap`.
- The arm64 boot firmware hands over nothing new.

**The kext**

- On arm64e, a client can route another MAC policy's operation, not only AMFI's.
  A route's symbol may carry a `<policy>:` prefix, as in
  `Sandbox:file_check_mmap`; a bare operation name stays AMFI's. Graft shadows
  AMFI, the default, and the Sandbox policy, and keeps a separate shadow per
  policy, so a client routing the same operation on two policies holds each
  policy's own original. It finds AMFI by its admission ops as before, and any
  other policy by its registered name (`mpc_name`) within its kext's image.
  Every route in one call names the same policy; a second policy is a second
  call. x86-64 is unchanged.

**The SDK**

- `graft_route_request` keeps its three fields, so a client that already routes
  AMFI's operations rebuilds unchanged. On arm64e the policy is named in the
  route's symbol; on x86-64, where the symbol is a kernel function, the
  separator never appears, so nothing changes.

## 0.2.0

Graft serves any kext, and names none of the kexts it serves. Release 0.1.0
bound one consumer and routed for one client, both named in `src/Policy.h`,
and opened the consumer's gate only on one PCI device, which the SDK named.

**Upgrading**

- Rebuild every bound consumer with this release's SDK. The manifest format is
  now version 4 for x86-64 and version 5 for arm64e, and Graft reads no other.
  It refuses a consumer built with an earlier SDK with the reason
  `consumer manifest version V is not one this Graft reads; rebuild the
  consumer with this release's SDK`.
- An owned client needs no rebuild. `Graft.h` is unchanged, and Graft still
  declares `OSBundleCompatibleVersion` 0.1.0, so a client that lists 0.1.0
  loads with this release.
- The arm64 boot firmware hands over nothing new.

**The kext**

- Binds any number of bound consumers, found by their manifest. At start
  Graft looks through every placed kext, the Boot collection's fileset entries
  on x86-64 and the firmware's `/chosen/ambrosia` nodes on arm64e, and keeps
  each one whose `__DATA,__graft` section starts with the manifest's magic.
  Each consumer binds, waits or is refused on its own, and reports under its
  own `GraftClient.<bundle id>`.
- Opens a consumer's activation gate on any provider its personalities match.
  The manifest carries each personality's provider matching, and Graft opens
  the gate on every nub it matches, present at the bind or published later. A
  consumer whose provider matching does not parse, or names no
  `IOProviderClass`, is refused before anything is written.
- Serves any placed kext as an owned client: a call is served when the bundle
  identifier it passes names a kext placed at boot. On both architectures a
  route's replacement must lie in the client's own placed code, and a client
  whose image Graft cannot find is refused.
- Route limits: up to 16 routes in one request, up from 6. On x86-64, 32 route
  slots are shared first come first served by every client and Graft's own two
  routes, up from 8. A function another client holds is refused, naming that
  client.
- On arm64e, several clients can route. Each request copies the current AMFI
  policy, AMFI's own or the newest shadow, and swaps the policy list's element
  to the copy with one compare-and-exchange. An operation an earlier client
  routed is refused to the next, naming that client.
- On arm64e, starts each library a consumer's manifest declares, with
  `OSKextLoadKextWithIdentifier`, before binding against it, and refuses the
  consumer if that start fails. `Graft-arm64e.kext` no longer lists a display
  family in its `OSBundleLibraries`.

**The SDK**

- `graft-kext` records each personality's provider matching in the manifest:
  the personality less `IOClass`, `CFBundleIdentifier`, `IOProbeScore` and
  `IOMatchCategory`. It requires each personality to name an
  `IOProviderClass`, and no longer requires one PCI device. It refuses a
  personality whose `IOPropertyMatch` already holds the gate's key, as a
  staged Info.plist's do, or whose `IOPropertyExistsMatch` names it.

**Examples and tests**

- The examples and the test kexts carry bundle identifiers of their own.
  `examples/hello-consumer` matches `IOResources`, in an `IOMatchCategory` of
  its own, and `tests/kexts/gate-probe` matches the PCI host bridge by its
  class, so both run in a guest without a particular device. The host test
  fixtures match device classes.

**Tools**

- `make lint` checks that no file under `src/` or `sdk/` names a bundle
  identifier other than Graft's own and Apple's.
- `hook-symbols.txt` lists only the kernel symbols Graft itself uses, and
  `hook-symbols.py --symbols FILE` checks a client's own list.
- `boot-core.py` boots any number of consumers and clients, given as
  `--consumer KEXT STATE` and `--client KEXT STATE`, and reads the guest's
  kernel log with `/usr/bin/log`. `tests/kexts/gate-probe` records its results
  as `GraftGateProbe.<category>`.

**Documentation**

- The guides read Graft's steps from `GraftLog` in the IORegistry. On x86-64
  the unified log keeps none of the lines an OpenCore-injected kext writes with
  `IOLog`, Graft's included. On arm64e it keeps Graft's lines but not a
  client's own `IOLog` lines, so a client logs through `graft_client_log`.

## 0.1.0

The first release.

**The kext**

- One binary per architecture, x86-64 and arm64e, for every macOS release it
  supports. Graft checks no macOS version: it decides from the running
  system's symbols, class sizes, vtable slots and IOKit answers, and refuses
  by name in its log and in the IORegistry when something is missing.
- Starts from its own kmod start routine, with SIP on and no boot-args.
- Binds one bound consumer against the System kernel collection by symbol
  name, from the manifest its build embeds: imports by candidate name or
  fallback, inherited vtable slots from the live parent, every write in one
  transaction. It then opens the consumer's activation gate on every matching
  device nub, including one published after the bind.
- On arm64e, builds a consumer's vtable at bind time for a parent class that
  has no header, in the running release's slot order, signing each slot for
  its address.
- Routes kernel functions for one owned client: kernel-text trampolines on
  x86-64, before BSD starts, and a shadow of AMFI's MAC policy table on
  arm64e, installed by one atomic swap. The client keeps each original in a
  `void *` and converts it at the call on both architectures.
- Publishes `GraftState`, `GraftReason`, `GraftLog` and
  `GraftClient.<bundle id>` on the IORegistry root.

**The SDK**

- `Graft.h` and `Start.cpp` for an owned client.
- `consumer.mk` and `graft-kext`, a C++17 command built from source by the
  consumer's build, which probes class layouts, writes and validates the
  manifest, stages the dormant consumer, and checks a staged consumer in a
  collection OpenCore prelinked. A consumer's build needs Xcode and nothing
  else.

**Releases**

- A release is the tagged source tree, every file the repository tracks at
  the tag, plus both kexts built from it. CI builds it on macOS with the Xcode
  `.xcode-version` names and publishes it as `graft-<version>.zip` on a pushed
  tag. `tools/vendor.py` copies a release zip into another repository after
  checking it against its `SHA256SUMS`.
