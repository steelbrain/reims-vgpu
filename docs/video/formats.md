# Every video format, by guest and host route

This table lists, for each format a lab card's driver decodes or encodes, what the reims-graphics
device gives each guest. The two guest routes are:
- **x86-64:** AppleGVA's vendor-driver route, over our Metal bundle's video driver.
- **arm64:** VideoToolbox's paravirtual route, over the arm64e kext.

[devices.md](devices.md), "Which hardware", describes both routes.

What each card lists comes from the drivers' own answers:
- The Radeon 780M, RX 7900 XTX, Iris Xe and RTX 3090: `vainfo -a`, and for the 3090
  `cuvidGetDecoderCaps` and NVENC's queries, run on 2026-11-27 in potluck jobs m3-max-77185 to
  m3-max-77188.
- The UHD 630 on Windows: its list in devices.md, "Which hardware".

What the device offers comes from the code:
- Each arm's caps: `caps_of` and `guest_encoders` in `graphics/vaapi.rs`, and `vp9_caps`,
  `decode_caps` and `guest_encoders` in `graphics/nvidia.rs`.
- The x86-64 kext's keys: `guest/kext/src/RgfxVideoCodecs.hpp`.
- The paravirtual decoders and their `dsta` refusals: `graphics.rs` and `graphics/vt.rs`.

The key, for each cell:
- **offered**: the guest decodes or encodes the format on the host's GPU.
- **none listed**: the card's driver lists no decoder or encoder for the format.
- **F*n***: a finding, a reason no route carries the format, with its evidence below.
- **N*n***: not built, with its reason below.
- **G1**: a gap, a format the code could offer and does not.
- **Q*n***: not studied.

## x86-64 guests

| format | dir | 780M, XTX (radeonsi) | Iris Xe (iHD) | RTX 3090 (NVDEC, NVENC) | UHD 630, Windows (vaon12) | Mac host |
|---|---|---|---|---|---|---|
| H.264 Constrained Baseline, Main, High, 4:2:0 8-bit | decode | offered | offered | offered | offered | N2 |
| H.264 Constrained Baseline, Main, High | encode | offered | offered | offered | N1 | N2 |
| H.264 High 10, 4:2:2, 4:4:4 | decode | none listed | none listed | none listed | none listed | N2 |
| H.264 High 4:4:4, Stereo | encode | none listed | none listed | F5 | none listed | N2 |
| HEVC Main, Main 10, Main Still Picture | decode | offered | offered | offered | offered | N2 |
| HEVC Main, Main 10 | encode | offered | offered | offered where NVENC codes a frame in place | N1 | N2 |
| HEVC Main 12, 4:2:2, 4:4:4 (range extensions) | decode | none listed | F2 | F2 | Q3 | N2 |
| HEVC range extensions, SCC | encode | none listed | Q2 | Q2 (4:4:4) | none listed | N2 |
| VP9, every profile | decode | F3 | F3 | F3 | Q3 | N2 |
| VP9 | encode | none listed | F5 | none listed | none listed | N2 |
| AV1 | decode | F4 | F4 | F4 | Q3 | N2 |
| AV1 | encode | F5 | none listed | none listed | none listed | N2 |
| JPEG | decode, encode | Q1 | Q1 | Q1 | Q3 | N2 |
| MPEG-1, MPEG-2, MPEG-4 Part 2, VC-1, VP8 | decode | none listed | F5 | F5 | Q3 | N2 |

## arm64 guests

| format | dir | 780M, XTX (radeonsi) | Iris Xe (iHD) | RTX 3090 (NVDEC, NVENC) | UHD 630, Windows (vaon12) | Mac host |
|---|---|---|---|---|---|---|
| H.264 Constrained Baseline, Main, High, 4:2:0 8-bit | decode | offered | offered | offered | offered | N2 |
| H.264 Constrained Baseline, Main, High | encode | offered | offered | offered | N1 | N2 |
| H.264 High 10, 4:2:2 | decode | none listed | none listed | none listed | none listed | N2 |
| HEVC Main, Main 10, Main Still Picture | decode | offered | offered | offered | offered | N2 |
| HEVC Main, Main 10 | encode | offered | offered | offered | N1 | N2 |
| HEVC range extensions, 4:2:0 at 8 and 10 bits | decode | none listed | N3 | offered | Q3 | N2 |
| HEVC Main 12 (4:2:0, 12 bits) | decode | none listed | offered | offered | Q3 | N2 |
| HEVC 4:2:2 at 8, 10 and 12 bits | decode | none listed | offered | none listed | Q3 | N2 |
| HEVC 4:4:4 at 8, 10 and 12 bits | decode | none listed | offered | offered | Q3 | N2 |
| HEVC range extensions, SCC | encode | none listed | Q2 | Q2 (4:4:4) | none listed | N2 |
| VP9 profile 0 (4:2:0, 8 bits) | decode | offered | offered | offered | Q3 | N2 |
| VP9 profile 2 at 10 bits | decode | offered | offered | offered | Q3 | N2 |
| VP9 profile 2 at 12 bits | decode | none listed | offered | G1 | Q3 | N2 |
| VP9 profiles 1 and 3, 4:4:4 | decode | none listed | offered | none listed | Q3 | N2 |
| VP9 profiles 1 and 3, 4:2:2 | decode | none listed | F8 | none listed | Q3 | N2 |
| VP9 | encode | none listed | F5 | none listed | none listed | N2 |
| AV1 Main (4:2:0, 8 and 10 bits) | decode | offered | offered | offered (F9) | Q3 | N2 |
| AV1 Professional, 4:2:0 at 12 bits (the XTX) | decode | F7 | none listed | none listed | Q3 | N2 |
| AV1 | encode | F5 | none listed | none listed | none listed | N2 |
| JPEG | decode, encode | F6 | F6 | F6 | Q3 | N2 |
| MPEG-1, MPEG-2, MPEG-4 Part 2, VC-1, VP8 | decode | none listed | F5 | F5 | Q3 | N2 |

## Findings

- **F2. HEVC's range extensions on x86-64 guests.** AppleGVA calls our driver for every range
  extensions profile, but it always hands over a 4:2:0 destination: 10 bits in two planes for
  10- and 12-bit streams, and 8 bits for 8-bit 4:2:2 and 4:4:4. A picture can't land whole in
  it, so the guest keeps its software decoder, which keeps the full picture. Evidence: boots
  m3-max-77246 and m3-max-77257 (Iris Xe), and commit cf3c32173d.
- **F3. VP9 decode on x86-64 guests.** AppleGVA hands our driver whole frames but never names
  each picture's output surface: in boot m3-max-77247 (Radeon 780M), 0 of 60 outputs were named.
  It refuses profiles 1 and 3 at the session's create (−12910). Boots m3-max-77225 (RTX 3090)
  and m3-max-77247.
- **F4. AV1 decode on x86-64 guests.** Neither AppleGVA nor the x86-64 plug-ins have an AV1
  decoder ([devices.md](devices.md), "AV1 on arm64 guests").
- **F5. MPEG-1, MPEG-2, MPEG-4 Part 2, VC-1 and VP8 decode; VP9 and AV1 encode; H.264 High 4:4:4
  and Stereo encode.** On either guest, no key or codec entry in the guest's frameworks lets a GPU
  driver take these ([known-issues.md](../known-issues.md), "Some video formats don't use your
  GPU", and commit cf3c32173d).
- **F6. JPEG on arm64 guests.** The guest's image path looks up Apple's own JPEG and scaler
  services by name, finds neither, and decodes in software. No route an app uses sends a decode,
  though the device's JPEG decoder answers within 1 of the reference when called directly. JPEG
  encode is closed with it. Evidence: boots m3-max-77292, m3-max-77293 and m3-max-77294, and
  commits e6a0ceb632 and bd2a54f3f0.
- **F7. AV1 beyond 4:2:0 at 8 and 10 bits.** The guest's AV1 decoder takes 4:2:0 at 8 and 10
  bits. A 12-bit picture would lose two bits on its way to the guest, and macOS in a VM has no AV1
  decoder of its own ([known-issues.md](../known-issues.md)).
- **F8. VP9 4:2:2 on iHD.** iHD's profile 1 and 3 decoders make 4:2:2 render targets but list no
  4:2:2 surfaces, and they fail a 4:2:2 frame's decode into any surface ([devices.md](devices.md),
  "VP9's profiles 1 and 3 on arm64 guests").
- **F9. AV1 superres on NVDEC.** The RTX 3090's decoder fails each frame of a superres stream that
  references earlier frames ([known-issues.md](../known-issues.md)). Other AV1 streams are
  offered.
- **F1.** H.264's other formats need no finding here, since no lab card lists them. On an x86-64
  guest, AppleGVA's session create fails for 4:2:2, 4:4:4, monochrome, lossless and interlaced
  streams, as it does on a Mac. High 10 decodes wrongly on a Mac ([bugs.md](bugs.md), D25).

## Not built

- **N1. Encode on Windows hosts.** The Windows arm opens with no encoder (`open_on_rt`, `encodes:
  false`), because the runtime imports no shared Direct3D 12 texture to write an encoder's input
  through. On the lab's Windows GPU there is also nothing to encode with: the UHD 630's `vaon12`
  lists no encoder ([devices.md](devices.md), "Which hardware").
- **N2. Mac hosts.** A Mac has no video arm. A VideoToolbox arm waits on the owner's word for a
  guest disk on the M3.
- **N3. HEVC's range extensions profiles at 4:2:0, 8 and 10 bits, on iHD.** iHD's Main 12 decoder
  lists P012 and P016 alone, so these streams have no 8- or 10-bit surface. They need a
  conversion path of their own. Ordered as part 4's V12, not yet built.

## Gaps and open cells

- **G1. VP9 profile 2 at 12 bits on NVDEC.** The RTX 3090 lists it (m3-max-77186), but NVDEC's
  `vp9_caps` and `declines_vp9` take profile 0 and profile 2 at 10 bits alone. iHD's 12-bit VP9
  lands as P012 into `tv20`, and NVDEC's 12-bit HEVC as P016 into `tv20`, so the same route would
  carry it.
- **Q1. JPEG on x86-64 guests.** AppleGVA's strings mention a JPEG hardware decoder, and no
  registry key for one was seen. The JPEG lane studied only arm64 guests.
- **Q2. HEVC range extensions and SCC encode.** The Iris Xe encodes them, and the RTX 3090
  encodes 4:4:4. Neither guest's route has been studied for them.
- **Q3. The UHD 630's other formats.** On file is only that `vaon12` decodes H.264 and HEVC Main
  and Main 10 there. Its VP9, AV1 and range extensions answers are not.
