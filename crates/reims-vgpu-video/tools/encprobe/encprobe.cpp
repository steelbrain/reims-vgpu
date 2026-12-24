// Built with mingw-w64 and the headers of Vulkan, into one file that needs no other:
//   x86_64-w64-mingw32-g++ -std=c++17 -Os -s -fno-exceptions -fno-rtti -mconsole -static encprobe.cpp -ldxgi -ld3d12 -o encprobe.exe
// encprobe: which video a graphics card's Windows driver encodes. For each card, one table of what Direct3D 12 video encoding answers for H.264 and HEVC, whether Vulkan can write
// into a Direct3D 12 texture, what Vulkan Video lists, and 30 pictures of HEVC in each depth encoded and decoded back. It names the card, its driver and Windows' build, and no user, machine or path. It writes no file unless ENCPROBE_KEEP names one, changes no setting
// and opens no connection. Each check runs in a process of its own, so that a driver that crashes ends that check alone.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <initguid.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <d3d12video.h>
#include <dxva.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mftransform.h>
#include <mferror.h>
#include <icodecapi.h>
#include <codecapi.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>

// Every line goes to the window and to the text file beside the program, whose name the checks' own processes take from the environment.
static void say(const char *f, ...) {
  va_list a; va_start(a, f); vprintf(f, a); va_end(a); fflush(stdout);
  const wchar_t *to = _wgetenv(L"ENCPROBE_TXT"); FILE *t = to ? _wfopen(to, L"ab") : nullptr; if (t) { va_start(a, f); vfprintf(t, f, a); va_end(a); fclose(t); }
}

// The questions mingw-w64's header has numbers for but no structures. The two whose node index Microsoft's text writes as 64 bits wide are asked both ways: a wrong size is refused.
template <class N> struct CodecQ { N node; D3D12_VIDEO_ENCODER_CODEC codec; BOOL ok; };
template <class N> struct InputQ { N node; D3D12_VIDEO_ENCODER_CODEC codec; D3D12_VIDEO_ENCODER_PROFILE_DESC profile; DXGI_FORMAT format; BOOL ok; };
struct LevelQ { UINT node; D3D12_VIDEO_ENCODER_CODEC codec; D3D12_VIDEO_ENCODER_PROFILE_DESC profile; BOOL ok; D3D12_VIDEO_ENCODER_LEVEL_SETTING lo, hi; };
struct RatioCountQ { UINT node; D3D12_VIDEO_ENCODER_CODEC codec; UINT count; };
struct Ratio { UINT64 w, h; };
struct SizeQ { UINT node; D3D12_VIDEO_ENCODER_CODEC codec; UINT count; BOOL ok; D3D12_VIDEO_ENCODER_PICTURE_RESOLUTION_DESC lo, hi; UINT mw, mh; Ratio *ratios; };

static const char *H264_LEVELS[] = {"1", "1b", "1.1", "1.2", "1.3", "2", "2.1", "2.2", "3", "3.1", "3.2", "4", "4.1", "4.2", "5", "5.1", "5.2", "6", "6.1", "6.2"};
static const char *HEVC_LEVELS[] = {"1", "2", "2.1", "3", "3.1", "4", "4.1", "5", "5.1", "5.2", "6", "6.1", "6.2"};
template <size_t N> static const char *of(const char *(&names)[N], int i) { return i >= 0 && i < (int)N ? names[i] : "?"; }

static IDXGIAdapter1 *adapter(UINT i) {
  IDXGIFactory1 *f = nullptr; IDXGIAdapter1 *a = nullptr;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&f)))) return nullptr;
  if (f->EnumAdapters1(i, &a) != S_OK) a = nullptr;
  f->Release();
  return a;
}

// ---- one kind of stream: a codec, a profile and the picture format it takes

struct Kind { const char *name; D3D12_VIDEO_ENCODER_CODEC codec; int profile; DXGI_FORMAT format; };
static const Kind KINDS[] = {
  {"H.264 Main", D3D12_VIDEO_ENCODER_CODEC_H264, D3D12_VIDEO_ENCODER_PROFILE_H264_MAIN, DXGI_FORMAT_NV12},
  {"H.264 High", D3D12_VIDEO_ENCODER_CODEC_H264, D3D12_VIDEO_ENCODER_PROFILE_H264_HIGH, DXGI_FORMAT_NV12},
  {"HEVC Main", D3D12_VIDEO_ENCODER_CODEC_HEVC, D3D12_VIDEO_ENCODER_PROFILE_HEVC_MAIN, DXGI_FORMAT_NV12},
  {"HEVC Main 10", D3D12_VIDEO_ENCODER_CODEC_HEVC, D3D12_VIDEO_ENCODER_PROFILE_HEVC_MAIN10, DXGI_FORMAT_P010},
};
static const int NK = 4;

struct Asked {   // what the driver answered for one kind, and the configuration an encoder of it would be made with
  D3D12_VIDEO_ENCODER_PROFILE_H264 p264; D3D12_VIDEO_ENCODER_PROFILE_HEVC p265; D3D12_VIDEO_ENCODER_PROFILE_DESC profile;
  D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264 c264; D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC c265; D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION config;
  D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE_H264 g264; D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE_HEVC g265; D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE gop;
  D3D12_VIDEO_ENCODER_RATE_CONTROL_CQP cqp; D3D12_VIDEO_ENCODER_RATE_CONTROL rate;
};

enum Row { LISTED, LEVELS, TAKES, SIZES, STEP, RATES, REFRESH, REFS, BLOCKS, TOOLS, PLAIN, R720, R1080, R2160, MORE, NROWS };
static const char *ROWS[] = {"encoder listed", "levels", "takes", "sizes", "size step", "rate control", "intra refresh", "references", "block sizes", "tools", "P pictures",
                             "1280x720", "1920x1080", "3840x2160", "changes while running"};
struct Table { char cell[NROWS][NK][160]; };
static void put(char (&c)[160], const char *f, ...) {
  size_t n = strlen(c); va_list a; va_start(a, f); vsnprintf(c + n, sizeof c - n, f, a); va_end(a);
}

static bool codec_listed(ID3D12VideoDevice *v, D3D12_VIDEO_ENCODER_CODEC c, HRESULT &hr) {
  CodecQ<UINT> q = {0, c, FALSE};
  if (SUCCEEDED(hr = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_CODEC, &q, sizeof q))) return q.ok;
  CodecQ<UINT64> w = {0, c, FALSE}; HRESULT h2 = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_CODEC, &w, sizeof w);
  if (SUCCEEDED(h2)) { hr = h2; return w.ok; }
  return false;
}
static bool takes(ID3D12VideoDevice *v, const Kind &k, Asked &a, DXGI_FORMAT f) {
  InputQ<UINT> q = {0, k.codec, a.profile, f, FALSE};
  if (SUCCEEDED(v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_INPUT_FORMAT, &q, sizeof q))) return q.ok;
  InputQ<UINT64> w = {0, k.codec, a.profile, f, FALSE};
  return SUCCEEDED(v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_INPUT_FORMAT, &w, sizeof w)) && w.ok;
}

static void set_kind(const Kind &k, Asked &a) {
  memset(&a, 0, sizeof a);
  a.p264 = (D3D12_VIDEO_ENCODER_PROFILE_H264)k.profile; a.p265 = (D3D12_VIDEO_ENCODER_PROFILE_HEVC)k.profile;
  a.cqp = {24, 26, 26};
  a.rate.Mode = D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_CQP; a.rate.ConfigParams.DataSize = sizeof a.cqp; a.rate.ConfigParams.pConfiguration_CQP = &a.cqp; a.rate.TargetFrameRate = {60, 1};
  if (k.codec == D3D12_VIDEO_ENCODER_CODEC_H264) {
    a.profile.DataSize = sizeof a.p264; a.profile.pH264Profile = &a.p264;
    a.config.DataSize = sizeof a.c264; a.config.pH264Config = &a.c264;
    a.g264 = {0, 1, 2, 4, 4}; a.gop.DataSize = sizeof a.g264; a.gop.pH264GroupOfPictures = &a.g264;   // one IDR picture, then P pictures alone
  } else {
    a.profile.DataSize = sizeof a.p265; a.profile.pHEVCProfile = &a.p265;
    a.config.DataSize = sizeof a.c265; a.config.pHEVCConfig = &a.c265;
    a.g265 = {0, 1, 4}; a.gop.DataSize = sizeof a.g265; a.gop.pHEVCGroupOfPictures = &a.g265;
  }
}

// HEVC's block sizes: the caller proposes a set and the driver takes it or not. Every set HEVC allows is asked, the largest range first; the first one taken is the one used.
static int hevc_blocks(ID3D12VideoDevice *v, const Kind &k, Asked &a, D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_HEVC &first, char (&cell)[160], HRESULT &last) {
  int sets = 0; last = S_OK;
  for (int cmax = 3; cmax >= 1; cmax--) for (int cmin = 0; cmin <= cmax; cmin++) for (int tmin = 0; tmin <= 3; tmin++) for (int tmax = 3; tmax >= tmin; tmax--) {
    // coding units are 8 << c, transform units 4 << t: the smallest transform is smaller than the smallest coding unit, and the largest no larger than the largest
    if (tmin > cmin || tmax > cmax + 1) continue;
    bool taken = false;
    for (int depth = cmax + 1 - tmin; depth >= 0 && !taken; depth--) {
      D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_HEVC s = {};
      s.MinLumaCodingUnitSize = (D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_CUSIZE)cmin; s.MaxLumaCodingUnitSize = (D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_CUSIZE)cmax;
      s.MinLumaTransformUnitSize = (D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_TUSIZE)tmin; s.MaxLumaTransformUnitSize = (D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_TUSIZE)tmax;
      s.max_transform_hierarchy_depth_inter = s.max_transform_hierarchy_depth_intra = (UCHAR)depth;
      D3D12_FEATURE_DATA_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT q = {0, k.codec, a.profile, FALSE, {}};
      q.CodecSupportLimits.DataSize = sizeof s; q.CodecSupportLimits.pHEVCSupport = &s;
      HRESULT hr = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT, &q, sizeof q);
      if (FAILED(hr)) { last = hr; continue; }
      if (!q.IsSupported) continue;
      taken = true;
      if (sets++ == 0) first = s;
      if (sets <= 2) put(cell, "%sCU %d-%d TU %d-%d depth %d/%d", sets > 1 ? "; " : "", 8 << s.MinLumaCodingUnitSize, 8 << s.MaxLumaCodingUnitSize, 4 << s.MinLumaTransformUnitSize,
                         4 << s.MaxLumaTransformUnitSize, s.max_transform_hierarchy_depth_inter, s.max_transform_hierarchy_depth_intra);
    }
  }
  if (sets > 2) put(cell, "; %d more", sets - 2);
  return sets;
}

static void why_not(char (&c)[160], UINT f) {
  static const struct { UINT bit; const char *what; } W[] = {{0x1, "codec"}, {0x8, "input format"}, {0x10, "codec configuration"}, {0x20, "rate control mode"}, {0x40, "rate control settings"},
    {0x80, "intra refresh"}, {0x100, "slices"}, {0x200, "size"}, {0x800, "picture order"}};
  put(c, "no:"); UINT rest = f;
  for (auto &w : W) if (f & w.bit) { put(c, " %s", w.what); rest &= ~w.bit; }
  if (rest || !f) put(c, " 0x%x", f);
}

struct Found { UINT flags; D3D12_FEATURE_DATA_VIDEO_ENCODER_RESOLUTION_SUPPORT_LIMITS limits; D3D12_VIDEO_ENCODER_LEVEL_TIER_CONSTRAINTS_HEVC level; };   // at 1920x1080
static UINT supported(ID3D12VideoDevice *v, const Kind &k, Asked &a, UINT w, UINT h, char (&c)[160], Found *found = nullptr) {
  D3D12_VIDEO_ENCODER_PROFILE_H264 sp4 = {}; D3D12_VIDEO_ENCODER_PROFILE_HEVC sp5 = {}; D3D12_VIDEO_ENCODER_LEVELS_H264 sl4 = {}; D3D12_VIDEO_ENCODER_LEVEL_TIER_CONSTRAINTS_HEVC sl5 = {};
  D3D12_VIDEO_ENCODER_PICTURE_RESOLUTION_DESC size = {w, h}; D3D12_FEATURE_DATA_VIDEO_ENCODER_RESOLUTION_SUPPORT_LIMITS limits = {};
  D3D12_FEATURE_DATA_VIDEO_ENCODER_SUPPORT s = {};
  s.Codec = k.codec; s.InputFormat = k.format; s.CodecConfiguration = a.config; s.CodecGopSequence = a.gop; s.RateControl = a.rate;
  s.ResolutionsListCount = 1; s.pResolutionList = &size; s.MaxReferenceFramesInDPB = 1; s.pResolutionDependentSupport = &limits;
  bool h264 = k.codec == D3D12_VIDEO_ENCODER_CODEC_H264;
  if (h264) { s.SuggestedProfile.DataSize = sizeof sp4; s.SuggestedProfile.pH264Profile = &sp4; s.SuggestedLevel.DataSize = sizeof sl4; s.SuggestedLevel.pH264LevelSetting = &sl4; }
  else { s.SuggestedProfile.DataSize = sizeof sp5; s.SuggestedProfile.pHEVCProfile = &sp5; s.SuggestedLevel.DataSize = sizeof sl5; s.SuggestedLevel.pHEVCLevelSetting = &sl5; }
  HRESULT hr = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_SUPPORT, &s, sizeof s);
  if (FAILED(hr)) { put(c, "error %08lx", (unsigned long)hr); return 0; }
  if (!(s.SupportFlags & D3D12_VIDEO_ENCODER_SUPPORT_FLAG_GENERAL_SUPPORT_OK) || s.ValidationFlags) { why_not(c, s.ValidationFlags); return 0; }
  put(c, "yes, level %s", h264 ? of(H264_LEVELS, sl4) : of(HEVC_LEVELS, sl5.Level));
  if (limits.SubregionBlockPixelsSize) put(c, ", blocks of %u", limits.SubregionBlockPixelsSize);
  if (found) *found = {(UINT)s.SupportFlags, limits, sl5};
  return s.SupportFlags;
}

static void ask(ID3D12VideoDevice *v, int i, Table &t, Asked &a, Found *found = nullptr) {
  const Kind &k = KINDS[i]; set_kind(k, a); HRESULT hr; bool h264 = k.codec == D3D12_VIDEO_ENCODER_CODEC_H264;
  if (!codec_listed(v, k.codec, hr)) { if (FAILED(hr)) put(t.cell[LISTED][i], "error %08lx", (unsigned long)hr); else put(t.cell[LISTED][i], "no"); return; }
  {
    D3D12_VIDEO_ENCODER_LEVELS_H264 l4[2] = {}; D3D12_VIDEO_ENCODER_LEVEL_TIER_CONSTRAINTS_HEVC l5[2] = {};
    LevelQ q = {}; q.codec = k.codec; q.profile = a.profile;
    if (h264) { q.lo.DataSize = q.hi.DataSize = sizeof l4[0]; q.lo.pH264LevelSetting = &l4[0]; q.hi.pH264LevelSetting = &l4[1]; }
    else { q.lo.DataSize = q.hi.DataSize = sizeof l5[0]; q.lo.pHEVCLevelSetting = &l5[0]; q.hi.pHEVCLevelSetting = &l5[1]; }
    hr = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_PROFILE_LEVEL, &q, sizeof q);
    if (FAILED(hr)) { put(t.cell[LISTED][i], "codec yes, profile error %08lx", (unsigned long)hr); return; }
    if (!q.ok) { put(t.cell[LISTED][i], "codec yes, profile no"); return; }
    put(t.cell[LISTED][i], "yes");
    if (h264) put(t.cell[LEVELS][i], "%s to %s", of(H264_LEVELS, l4[0]), of(H264_LEVELS, l4[1]));
    else put(t.cell[LEVELS][i], "%s to %s%s", of(HEVC_LEVELS, l5[0].Level), of(HEVC_LEVELS, l5[1].Level), l5[1].Tier ? " High tier" : "");
  }
  bool nv12 = takes(v, k, a, DXGI_FORMAT_NV12), p010 = takes(v, k, a, DXGI_FORMAT_P010);
  put(t.cell[TAKES][i], "%s", nv12 && p010 ? "NV12, P010" : nv12 ? "NV12" : p010 ? "P010" : "neither NV12 nor P010");
  {
    RatioCountQ n = {0, k.codec, 0}; v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_OUTPUT_RESOLUTION_RATIOS_COUNT, &n, sizeof n);
    if (n.count > 4096) n.count = 4096;
    SizeQ q = {}; q.codec = k.codec; q.count = n.count; q.ratios = (Ratio *)calloc(n.count + 1, sizeof(Ratio));
    hr = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_OUTPUT_RESOLUTION, &q, sizeof q);
    if (FAILED(hr)) put(t.cell[SIZES][i], "error %08lx", (unsigned long)hr);
    else if (!q.ok) put(t.cell[SIZES][i], "none");
    else { put(t.cell[SIZES][i], "%ux%u to %ux%u", q.lo.Width, q.lo.Height, q.hi.Width, q.hi.Height); put(t.cell[STEP][i], "%ux%u", q.mw, q.mh); if (n.count) put(t.cell[STEP][i], ", %u ratios", n.count); }
    free(q.ratios);
  }
  static const struct { D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE m; const char *n; } MODES[] = {{D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_CQP, "CQP"}, {D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_CBR, "CBR"},
    {D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_VBR, "VBR"}, {D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_QVBR, "QVBR"}};
  for (auto &m : MODES) {
    D3D12_FEATURE_DATA_VIDEO_ENCODER_RATE_CONTROL_MODE q = {0, k.codec, m.m, FALSE};
    if (SUCCEEDED(v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_RATE_CONTROL_MODE, &q, sizeof q)) && q.IsSupported) put(t.cell[RATES][i], "%s%s", t.cell[RATES][i][0] ? " " : "", m.n);
  }
  if (!t.cell[RATES][i][0]) put(t.cell[RATES][i], "none");
  {
    D3D12_VIDEO_ENCODER_LEVELS_H264 l4 = D3D12_VIDEO_ENCODER_LEVELS_H264_41; D3D12_VIDEO_ENCODER_LEVEL_TIER_CONSTRAINTS_HEVC l5 = {D3D12_VIDEO_ENCODER_LEVELS_HEVC_41, D3D12_VIDEO_ENCODER_TIER_HEVC_MAIN};
    D3D12_FEATURE_DATA_VIDEO_ENCODER_INTRA_REFRESH_MODE q = {}; q.Codec = k.codec; q.Profile = a.profile; q.IntraRefreshMode = D3D12_VIDEO_ENCODER_INTRA_REFRESH_MODE_ROW_BASED;
    if (h264) { q.Level.DataSize = sizeof l4; q.Level.pH264LevelSetting = &l4; } else { q.Level.DataSize = sizeof l5; q.Level.pHEVCLevelSetting = &l5; }
    hr = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_INTRA_REFRESH_MODE, &q, sizeof q);
    put(t.cell[REFRESH][i], "%s", FAILED(hr) ? "error" : q.IsSupported ? "rows" : "no");
  }
  {
    D3D12_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT_HEVC r = {};   // H.264's has the same five fields
    D3D12_FEATURE_DATA_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT q = {0, k.codec, a.profile, FALSE, {}}; q.PictureSupport.DataSize = sizeof r; q.PictureSupport.pHEVCSupport = &r;
    hr = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT, &q, sizeof q);
    if (FAILED(hr) || !q.IsSupported) put(t.cell[REFS][i], FAILED(hr) ? "error %08lx" : "none", (unsigned long)hr);
    else put(t.cell[REFS][i], "P %u, B %u+%u, long %u, DPB %u", r.MaxL0ReferencesForP, r.MaxL0ReferencesForB, r.MaxL1ReferencesForB, r.MaxLongTermReferences, r.MaxDPBCapacity);
  }
  if (h264) {
    D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_H264 s = {}; D3D12_FEATURE_DATA_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT q = {0, k.codec, a.profile, FALSE, {}};
    q.CodecSupportLimits.DataSize = sizeof s; q.CodecSupportLimits.pH264Support = &s;
    hr = v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT, &q, sizeof q);
    if (FAILED(hr) || !q.IsSupported) put(t.cell[TOOLS][i], FAILED(hr) ? "error %08lx" : "none", (unsigned long)hr);
    else {
      UINT f = s.SupportFlags; put(t.cell[TOOLS][i], "%s%s (0x%x)", f & 1 ? "CABAC" : "CAVLC only", f & 8 ? ", 8x8 transform" : "", f);
      if (f & 1) a.c264.ConfigurationFlags |= D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_FLAG_ENABLE_CABAC_ENCODING;
      if ((f & 8) && k.profile == D3D12_VIDEO_ENCODER_PROFILE_H264_HIGH) a.c264.ConfigurationFlags |= D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_FLAG_USE_ADAPTIVE_8x8_TRANSFORM;
    }
    put(t.cell[BLOCKS][i], "-"); put(t.cell[PLAIN][i], "P slices");
  } else {
    D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_HEVC s = {}; HRESULT last;
    if (!hevc_blocks(v, k, a, s, t.cell[BLOCKS][i], last)) { put(t.cell[BLOCKS][i], FAILED(last) ? "error %08lx" : "none taken", (unsigned long)last); return; }
    UINT f = s.SupportFlags; put(t.cell[TOOLS][i], "%s%s%s (0x%x)", f & 8 ? "SAO " : "", f & 0x20 ? "AMP needed " : f & 0x10 ? "AMP " : "", f & 0x40 ? "transform skip" : "", f);
    put(t.cell[PLAIN][i], f & 0x100 ? "as low-delay B slices" : "P slices");
    a.c265.MinLumaCodingUnitSize = s.MinLumaCodingUnitSize; a.c265.MaxLumaCodingUnitSize = s.MaxLumaCodingUnitSize; a.c265.MinLumaTransformUnitSize = s.MinLumaTransformUnitSize;
    a.c265.MaxLumaTransformUnitSize = s.MaxLumaTransformUnitSize; a.c265.max_transform_hierarchy_depth_inter = s.max_transform_hierarchy_depth_inter; a.c265.max_transform_hierarchy_depth_intra = s.max_transform_hierarchy_depth_intra;
    if (f & 0x20) a.c265.ConfigurationFlags |= D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_FLAG_USE_ASYMETRIC_MOTION_PARTITION;
    if (f & 8) a.c265.ConfigurationFlags |= D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_FLAG_ENABLE_SAO_FILTER;
  }
  supported(v, k, a, 1280, 720, t.cell[R720][i]); UINT f = supported(v, k, a, 1920, 1080, t.cell[R1080][i], found); supported(v, k, a, 3840, 2160, t.cell[R2160][i]);
  if (f) put(t.cell[MORE][i], "%s%s%s%s(0x%x)", f & 0x2 ? "rate " : "", f & 0x4 ? "size " : "", f & 0x800 ? "picture order " : "", f & 0x20 ? "[references in one texture array] " : "", f);
}

static void show(const Table &t) {   // a cell wider than its column goes on in the lines under it
  const int W = 24;
  say("  %-22s", ""); for (int i = 0; i < NK; i++) say(" %-*s", W, KINDS[i].name); say("\n");
  for (int r = 0; r < NROWS; r++) {
    const char *p[NK]; bool any = false;
    for (int i = 0; i < NK; i++) { p[i] = t.cell[r][i]; any |= *p[i] != 0; }
    if (!any) continue;
    for (int line = 0; any; line++) {
      any = false; say("  %-22s", line ? "" : ROWS[r]);
      for (int i = 0; i < NK; i++) {
        size_t n = strlen(p[i]), cut = n;
        if (n > (size_t)W) { cut = W; while (cut > 1 && p[i][cut] != ' ') cut--; if (cut <= 1) cut = W; }
        say(" %-*.*s", W, (int)cut, n ? p[i] : line ? "" : "-"); p[i] += cut; while (*p[i] == ' ') p[i]++; any |= *p[i] != 0;
      }
      say("\n");
    }
  }
}

static int list(UINT i) {
  IDXGIAdapter1 *a = adapter(i); if (!a) return 1;
  ID3D12Device *d = nullptr; HRESULT hr = D3D12CreateDevice(a, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d));
  if (FAILED(hr)) { say("  Direct3D 12: no device (error %08lx)\n", (unsigned long)hr); return 0; }
  ID3D12VideoDevice *v = nullptr; ID3D12VideoDevice3 *v3 = nullptr;
  if (FAILED(d->QueryInterface(IID_PPV_ARGS(&v)))) { say("  Direct3D 12: no video device\n"); return 0; }
  bool enc = SUCCEEDED(d->QueryInterface(IID_PPV_ARGS(&v3)));
  say("\n  Direct3D 12 video encoding%s. A size's row says whether constant quality with one IDR picture and P pictures alone is taken there.\n", enc ? "" : " (Windows itself has no encoder interface)");
  static Table t; static Asked asked; for (int k = 0; k < NK; k++) ask(v, k, t, asked);
  show(t);
  return 0;
}

// ---- Vulkan: whether it can write a Direct3D 12 texture, and what Vulkan Video lists

#define VKF(n) PFN_##n n = (PFN_##n)gipa(inst, #n)
struct Vk { PFN_vkGetInstanceProcAddr gipa; VkInstance inst; VkPhysicalDevice phys; VkPhysicalDeviceProperties props; VkExtensionProperties *ext; uint32_t next;
  bool has(const char *n) const { for (uint32_t i = 0; i < next; i++) if (!strcmp(ext[i].extensionName, n)) return true; return false; } };

static bool vulkan(IDXGIAdapter1 *a, Vk &vk) {
  memset(&vk, 0, sizeof vk); DXGI_ADAPTER_DESC1 desc; a->GetDesc1(&desc);
  HMODULE m = LoadLibraryA("vulkan-1.dll"); if (!m) { say("  Vulkan: not installed\n"); return false; }
  PFN_vkGetInstanceProcAddr gipa = vk.gipa = (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(m, "vkGetInstanceProcAddr"); VkInstance inst = nullptr;
  VKF(vkCreateInstance); VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ci = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ci.pApplicationInfo = &app;
  VkResult r = vkCreateInstance(&ci, nullptr, &inst); if (r) { say("  Vulkan: no instance (error %d)\n", r); return false; }
  vk.inst = inst; VKF(vkEnumeratePhysicalDevices); VKF(vkGetPhysicalDeviceProperties2); VKF(vkEnumerateDeviceExtensionProperties);
  VkPhysicalDevice p[16]; uint32_t n = 16; vkEnumeratePhysicalDevices(inst, &n, p);
  for (uint32_t i = 0; i < n; i++) {
    VkPhysicalDeviceDriverProperties dr = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES}; VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, &dr};
    VkPhysicalDeviceProperties2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id}; vkGetPhysicalDeviceProperties2(p[i], &q);
    if (!id.deviceLUIDValid || memcmp(id.deviceLUID, &desc.AdapterLuid, sizeof desc.AdapterLuid)) continue;
    vk.phys = p[i]; vk.props = q.properties;
    vkEnumerateDeviceExtensionProperties(p[i], nullptr, &vk.next, nullptr); vk.ext = (VkExtensionProperties *)calloc(vk.next + 1, sizeof *vk.ext); vkEnumerateDeviceExtensionProperties(p[i], nullptr, &vk.next, vk.ext);
    uint32_t w = q.properties.apiVersion; say("  Vulkan %u.%u.%u, %s %s\n", VK_API_VERSION_MAJOR(w), VK_API_VERSION_MINOR(w), VK_API_VERSION_PATCH(w), dr.driverName, dr.driverInfo);
    return true;
  }
  say("  Vulkan: no device for this card\n"); return false;
}

static int video(UINT i) {
  IDXGIAdapter1 *a = adapter(i); Vk vk; if (!a) return 1; say("\n"); if (!vulkan(a, vk)) return 0;
  PFN_vkGetInstanceProcAddr gipa = vk.gipa; VkInstance inst = vk.inst; VKF(vkGetPhysicalDeviceQueueFamilyProperties2); VKF(vkGetPhysicalDeviceVideoCapabilitiesKHR);
  static const char *EXT[] = {"VK_KHR_video_queue", "VK_KHR_video_encode_queue", "VK_KHR_video_encode_h264", "VK_KHR_video_encode_h265", "VK_KHR_video_encode_intra_refresh"};
  say("  Vulkan Video:"); int have = 0; for (auto e : EXT) if (vk.has(e)) { say(" %s", e + 7); have++; } say("%s\n", have ? "" : " no encoding extension");
  if (!vk.has(EXT[1]) || !vkGetPhysicalDeviceVideoCapabilitiesKHR) return 0;
  uint32_t n = 0; vkGetPhysicalDeviceQueueFamilyProperties2(vk.phys, &n, nullptr); if (n > 16) n = 16; VkQueueFamilyProperties2 f[16]; VkQueueFamilyVideoPropertiesKHR fv[16]; VkVideoCodecOperationFlagsKHR ops = 0;
  for (uint32_t j = 0; j < n; j++) { fv[j] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR}; f[j] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, &fv[j]}; }
  vkGetPhysicalDeviceQueueFamilyProperties2(vk.phys, &n, f); for (uint32_t j = 0; j < n; j++) ops |= fv[j].videoCodecOperations;
  for (int k = 0; k < NK; k++) {
    bool h264 = KINDS[k].codec == D3D12_VIDEO_ENCODER_CODEC_H264, ten = KINDS[k].format == DXGI_FORMAT_P010;
    VkVideoCodecOperationFlagBitsKHR op = h264 ? VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR : VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;
    say("    %-13s", KINDS[k].name); if (!(ops & op)) { say("no queue\n"); continue; }
    VkVideoEncodeH264ProfileInfoKHR p4 = {VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR}; p4.stdProfileIdc = KINDS[k].profile ? STD_VIDEO_H264_PROFILE_IDC_HIGH : STD_VIDEO_H264_PROFILE_IDC_MAIN;
    VkVideoEncodeH265ProfileInfoKHR p5 = {VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR}; p5.stdProfileIdc = ten ? STD_VIDEO_H265_PROFILE_IDC_MAIN_10 : STD_VIDEO_H265_PROFILE_IDC_MAIN;
    VkVideoProfileInfoKHR p = {VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, h264 ? (void *)&p4 : (void *)&p5}; p.videoCodecOperation = op; p.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR;
    p.lumaBitDepth = p.chromaBitDepth = ten ? VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR : VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
    VkVideoEncodeH264CapabilitiesKHR c4 = {VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR}; VkVideoEncodeH265CapabilitiesKHR c5 = {VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_CAPABILITIES_KHR};
    VkVideoEncodeCapabilitiesKHR ce = {VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR, h264 ? (void *)&c4 : (void *)&c5}; VkVideoCapabilitiesKHR c = {VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR, &ce};
    VkResult r = vkGetPhysicalDeviceVideoCapabilitiesKHR(vk.phys, &p, &c);
    if (r) { say("no (%d)\n", r); continue; }
    uint32_t m = ce.rateControlModes;
    say("%ux%u to %ux%u, step %ux%u, P references %u, DPB %u, %d-%d QP,%s%s%s%s", c.minCodedExtent.width, c.minCodedExtent.height, c.maxCodedExtent.width, c.maxCodedExtent.height, ce.encodeInputPictureGranularity.width,
        ce.encodeInputPictureGranularity.height, h264 ? c4.maxPPictureL0ReferenceCount : c5.maxPPictureL0ReferenceCount, c.maxDpbSlots, h264 ? c4.minQp : c5.minQp, h264 ? c4.maxQp : c5.maxQp,
        m & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR ? " CQP" : "", m & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR ? " CBR" : "", m & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR ? " VBR" : "", m ? "" : " default rate alone");
    if (!h264) say(", CTB 0x%x TU 0x%x", c5.ctbSizes, c5.transformBlockSizes);
    say("\n");
  }
  return 0;
}

static int share(UINT i) {
  IDXGIAdapter1 *a = adapter(i); Vk vk; ID3D12Device *d = nullptr; if (!a) return 1; if (FAILED(D3D12CreateDevice(a, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) return 0;
  say("\n  A picture shared by Direct3D 12 and Vulkan, so that it is encoded without a copy through the processor\n"); if (!vulkan(a, vk)) return 0;
  PFN_vkGetInstanceProcAddr gipa = vk.gipa; VkInstance inst = vk.inst;
  VKF(vkGetPhysicalDeviceImageFormatProperties2); VKF(vkGetPhysicalDeviceExternalBufferProperties); VKF(vkGetPhysicalDeviceExternalSemaphoreProperties); VKF(vkCreateDevice); VKF(vkGetDeviceProcAddr); VKF(vkGetPhysicalDeviceMemoryProperties);
  bool win32 = vk.has("VK_KHR_external_memory_win32"); say("    Vulkan's external memory for Windows: %s; semaphores: %s\n", win32 ? "yes" : "no", vk.has("VK_KHR_external_semaphore_win32") ? "yes" : "no");
  VkPhysicalDeviceExternalSemaphoreInfo es = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO}; es.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT; VkExternalSemaphoreProperties ep = {VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
  vkGetPhysicalDeviceExternalSemaphoreProperties(vk.phys, &es, &ep); say("    a Direct3D 12 fence as a Vulkan semaphore: %s\n", ep.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT ? "yes" : "no");
  VkPhysicalDeviceExternalBufferInfo eb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO}; eb.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; eb.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
  VkExternalBufferProperties bp = {VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES}; vkGetPhysicalDeviceExternalBufferProperties(vk.phys, &eb, &bp);
  say("    a Direct3D 12 buffer in Vulkan: %s\n", bp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT ? "yes" : "no");
  if (!win32) return 0;
  for (int ten = 0; ten < 2; ten++) {   // the other way Windows shares a picture, Direct3D 11's texture
    VkPhysicalDeviceExternalImageFormatInfo ex = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO}; ex.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT; VkPhysicalDeviceImageFormatInfo2 fi = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &ex};
    fi.format = ten ? VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 : VK_FORMAT_G8_B8R8_2PLANE_420_UNORM; fi.type = VK_IMAGE_TYPE_2D; fi.tiling = VK_IMAGE_TILING_OPTIMAL; fi.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkExternalImageFormatProperties xp = {VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES}; VkImageFormatProperties2 ip = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, &xp}; VkResult q = vkGetPhysicalDeviceImageFormatProperties2(vk.phys, &fi, &ip);
    say("    a Direct3D 11 %s texture in Vulkan: %s\n", ten ? "P010" : "NV12", !q && xp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT ? "yes" : "no");
  }
  VkDevice dev = nullptr; const char *en[] = {"VK_KHR_external_memory_win32"}; float one = 1; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueCount = 1; qi.pQueuePriorities = &one;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES}; f11.samplerYcbcrConversion = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f11}; di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi; di.enabledExtensionCount = 1; di.ppEnabledExtensionNames = en;
  VkResult r = vkCreateDevice(vk.phys, &di, nullptr, &dev); if (r) { say("    no Vulkan device (%d)\n", r); return 0; }
#define VKD(n) PFN_##n n = (PFN_##n)vkGetDeviceProcAddr(dev, #n)
  VKD(vkCreateImage); VKD(vkDestroyImage); VKD(vkGetImageMemoryRequirements); VKD(vkAllocateMemory); VKD(vkFreeMemory); VKD(vkBindImageMemory); VKD(vkGetMemoryWin32HandlePropertiesKHR);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(vk.phys, &mp);
  static const struct { const char *name; DXGI_FORMAT dx; VkFormat vk; } F[] = {{"NV12", DXGI_FORMAT_NV12, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM}, {"P010", DXGI_FORMAT_P010, VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16}};
  static const struct { const char *name; VkImageUsageFlags use; VkImageCreateFlags make; } U[] = {{"written by copies", VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0},
    {"written by shaders", VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT}};
  for (auto &f : F) for (int layout = 0; layout < 2; layout++) {
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT; D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; rd.Width = 1920; rd.Height = 1088; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = f.dx; rd.SampleDesc.Count = 1; rd.Flags = layout ? D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource *res = nullptr; HANDLE h = nullptr; HRESULT hr = d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
    say("    %s%s: ", f.name, layout ? ", for both at once" : ""); if (FAILED(hr)) { say("no shared texture (error %08lx)\n", (unsigned long)hr); continue; }
    if (FAILED(hr = d->CreateSharedHandle(res, nullptr, GENERIC_ALL, nullptr, &h))) { say("a texture, no handle to it (error %08lx)\n", (unsigned long)hr); continue; }
    say("shared by Direct3D 12");
    for (auto &u : U) {
      VkPhysicalDeviceExternalImageFormatInfo ex = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO}; ex.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
      VkPhysicalDeviceImageFormatInfo2 fi = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &ex}; fi.format = f.vk; fi.type = VK_IMAGE_TYPE_2D; fi.tiling = VK_IMAGE_TILING_OPTIMAL; fi.usage = u.use; fi.flags = u.make;
      VkExternalImageFormatProperties xp = {VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES}; VkImageFormatProperties2 ip = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, &xp};
      r = vkGetPhysicalDeviceImageFormatProperties2(vk.phys, &fi, &ip); say("; %s in Vulkan: ", u.name);
      if (r || !(xp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) { say("no (%d)", r); continue; }
      VkExternalMemoryImageCreateInfo xc = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO}; xc.handleTypes = ex.handleType; VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &xc}; ic.flags = u.make; ic.imageType = VK_IMAGE_TYPE_2D;
      ic.format = f.vk; ic.extent = {1920, 1088, 1}; ic.mipLevels = ic.arrayLayers = 1; ic.samples = VK_SAMPLE_COUNT_1_BIT; ic.usage = u.use; VkImage img = 0; VkDeviceMemory mem = 0;
      if ((r = vkCreateImage(dev, &ic, nullptr, &img))) { say("no image (%d)", r); continue; }
      VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, img, &mr); VkMemoryWin32HandlePropertiesKHR wp = {VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
      r = vkGetMemoryWin32HandlePropertiesKHR(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, h, &wp); uint32_t bits = mr.memoryTypeBits & (r ? ~0u : wp.memoryTypeBits), type = 0;
      while (type < mp.memoryTypeCount && !(bits >> type & 1)) type++;
      if (type == mp.memoryTypeCount) { say("no memory type"); vkDestroyImage(dev, img, nullptr); continue; }
      VkImportMemoryWin32HandleInfoKHR im = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR}; im.handleType = ex.handleType; im.handle = h; VkMemoryDedicatedAllocateInfo de = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &im}; de.image = img;
      VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &de}; ma.allocationSize = mr.size; ma.memoryTypeIndex = type;
      if ((r = vkAllocateMemory(dev, &ma, nullptr, &mem))) say("listed, not imported (%d)", r); else if ((r = vkBindImageMemory(dev, img, mem, 0))) say("listed, not bound (%d)", r); else say("yes");
      vkDestroyImage(dev, img, nullptr); if (mem) vkFreeMemory(dev, mem, nullptr);
    }
    say("\n"); CloseHandle(h); res->Release();
  }
  return 0;
}

// ---- Media Foundation: the encoders the card's driver gives Windows, and what each takes

static const GUID ENUM_LUID = {0x1d39518c, 0xe220, 0x4da8, {0xa0, 0x7f, 0xba, 0x17, 0x25, 0x52, 0xd6, 0xb1}};
static const GUID UNLOCK = {0xe5666d6b, 0x3422, 0x4eb6, {0xa4, 0x21, 0xda, 0x7d, 0xb1, 0xf8, 0xe2, 0x07}};
static const GUID FRIENDLY = {0x314ffbae, 0x5b41, 0x4c95, {0x9c, 0x19, 0x4e, 0x7d, 0x58, 0x6f, 0xac, 0xe3}};

// Loaded by name, as an edition of Windows without its media features has no mfplat.dll, and the rest of the list is to come out there too.
static struct { HRESULT(WINAPI *start)(ULONG, DWORD); HRESULT(WINAPI *type)(IMFMediaType **); HRESULT(WINAPI *attributes)(IMFAttributes **, UINT32);
  HRESULT(WINAPI *list)(GUID, UINT32, const MFT_REGISTER_TYPE_INFO *, const MFT_REGISTER_TYPE_INFO *, IMFAttributes *, IMFActivate ***, UINT32 *); } mf_;
static IMFMediaType *media_type(const GUID &sub, int profile) {
  IMFMediaType *t = nullptr; if (FAILED(mf_.type(&t))) return nullptr;
  t->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video); t->SetGUID(MF_MT_SUBTYPE, sub); t->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive); t->SetUINT64(MF_MT_FRAME_SIZE, (UINT64)1920 << 32 | 1080);
  t->SetUINT64(MF_MT_FRAME_RATE, (UINT64)60 << 32 | 1); t->SetUINT64(MF_MT_PIXEL_ASPECT_RATIO, (UINT64)1 << 32 | 1);
  if (profile) { t->SetUINT32(MF_MT_AVG_BITRATE, 8000000); t->SetUINT32(MF_MT_MPEG2_PROFILE, profile); }
  return t;
}
static int media(UINT i) {
  IDXGIAdapter1 *a = adapter(i); if (!a) return 1; DXGI_ADAPTER_DESC1 desc; a->GetDesc1(&desc);
  say("\n  Media Foundation, the driver's encoders at 1920x1080\n");
  HMODULE m = LoadLibraryExA("mfplat.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), ole = LoadLibraryExA("ole32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); if (!m || !ole) { say("    this Windows has no media features\n"); return 0; }
  *(void **)&mf_.start = (void *)GetProcAddress(m, "MFStartup"); *(void **)&mf_.type = (void *)GetProcAddress(m, "MFCreateMediaType"); *(void **)&mf_.attributes = (void *)GetProcAddress(m, "MFCreateAttributes"); *(void **)&mf_.list = (void *)GetProcAddress(m, "MFTEnum2");
  HRESULT(WINAPI * com)(void *, DWORD) = nullptr; *(void **)&com = (void *)GetProcAddress(ole, "CoInitializeEx"); if (!mf_.start || !mf_.type || !mf_.attributes || !mf_.list || !com) { say("    not asked, too old a Windows\n"); return 0; }
  if (FAILED(com(nullptr, COINIT_MULTITHREADED)) || FAILED(mf_.start(MF_VERSION, MFSTARTUP_FULL))) { say("    not started\n"); return 0; }
  static const struct { const char *name; const GUID *sub; int profile; } P[] = {{"H.264 High", &MFVideoFormat_H264, 100}, {"HEVC Main", &MFVideoFormat_HEVC, eAVEncH265VProfile_Main_420_8}, {"HEVC Main 10", &MFVideoFormat_HEVC, eAVEncH265VProfile_Main_420_10}};
  static const struct { const char *name; GUID id; } C[] = {{"QP a picture", CODECAPI_AVEncVideoEncodeQP}, {"QP by type", {0xaa70b610, 0xe03f, 0x450c, {0xad, 0x07, 0x07, 0x31, 0x4e, 0x63, 0x9c, 0xe7}}}, {"rate modes", CODECAPI_AVEncCommonRateControlMode},
    {"forced key", CODECAPI_AVEncVideoForceKeyFrame}, {"low latency", CODECAPI_AVLowLatencyMode}, {"B count", CODECAPI_AVEncMPVDefaultBPictureCount}, {"layers", CODECAPI_AVEncVideoTemporalLayerCount}, {"references", CODECAPI_AVEncVideoMaxNumRefFrame},
    {"long-term kept", CODECAPI_AVEncVideoLTRBufferControl}, {"long-term marked", CODECAPI_AVEncVideoMarkLTRFrame}, {"long-term used", CODECAPI_AVEncVideoUseLTRFrame}};
  for (auto &p : P) {
    IMFAttributes *at = nullptr; mf_.attributes(&at, 1); at->SetBlob(ENUM_LUID, (const UINT8 *)&desc.AdapterLuid, sizeof desc.AdapterLuid); MFT_REGISTER_TYPE_INFO to = {MFMediaType_Video, *p.sub}; IMFActivate **f = nullptr; UINT32 n = 0;
    HRESULT hr = mf_.list(MFT_CATEGORY_VIDEO_ENCODER, MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER, nullptr, &to, at, &f, &n); say("    %-13s", p.name);
    if (FAILED(hr) || !n) { say("no encoder%s\n", FAILED(hr) ? " (error)" : ""); continue; }
    WCHAR wide[128] = L""; char name[256] = ""; f[0]->GetString(FRIENDLY, wide, 128, nullptr); WideCharToMultiByte(CP_UTF8, 0, wide, -1, name, sizeof name - 1, nullptr, nullptr); say("%s: ", name);
    IMFTransform *t = nullptr; if (FAILED(hr = f[0]->ActivateObject(IID_PPV_ARGS(&t)))) { say("not made (error %08lx)\n", (unsigned long)hr); continue; }
    IMFAttributes *ta = nullptr; if (SUCCEEDED(t->GetAttributes(&ta)) && ta) ta->SetUINT32(UNLOCK, TRUE);
    DWORD in = 0, out = 0; t->GetStreamIDs(1, &in, 1, &out); ICodecAPI *c = nullptr; t->QueryInterface(IID_ICodecAPI, (void **)&c);
    if (FAILED(hr = t->SetOutputType(out, media_type(*p.sub, p.profile), 0))) { say("profile refused (error %08lx)\n", (unsigned long)hr); f[0]->ShutdownObject(); continue; }
    say("takes"); for (DWORD j = 0; j < 40; j++) { IMFMediaType *it = nullptr; if (FAILED(t->GetInputAvailableType(in, j, &it))) break; GUID g = {}; it->GetGUID(MF_MT_SUBTYPE, &g); DWORD cc = g.Data1; if (cc > 0xffff) say(" %c%c%c%c", (char)cc, (char)(cc >> 8), (char)(cc >> 16), (char)(cc >> 24)); else say(" #%lu", cc); }
    hr = t->SetInputType(in, media_type(p.profile == eAVEncH265VProfile_Main_420_10 && *p.sub == MFVideoFormat_HEVC ? MFVideoFormat_P010 : MFVideoFormat_NV12, 0), 0);
    if (FAILED(hr)) say("; its own format refused (error %08lx)", (unsigned long)hr); else say("; set up");
    if (c) { say("\n      has:"); const char *sep = " "; for (auto &q : C) if (c->IsSupported(&q.id) == S_OK) { say("%s%s", sep, q.name); sep = ", ";
        VARIANT lo, hi, st; memset(&lo, 0, sizeof lo); memset(&hi, 0, sizeof hi); memset(&st, 0, sizeof st); if (SUCCEEDED(c->GetParameterRange(&q.id, &lo, &hi, &st)) && (hi.vt == VT_UI4 || hi.vt == VT_UI8)) say(" %llu-%llu", (unsigned long long)(lo.vt == VT_UI8 ? lo.ullVal & 0xffff : lo.ulVal), (unsigned long long)(hi.vt == VT_UI8 ? hi.ullVal & 0xffff : hi.ulVal)); }
      // "QP by type" holds a value for each picture type in 16 bits: the lowest and highest of the first.
      VARIANT v; memset(&v, 0, sizeof v); v.vt = VT_UI4; v.ulVal = eAVEncCommonRateControlMode_Quality; hr = c->SetValue(&CODECAPI_AVEncCommonRateControlMode, &v); say("\n      constant QP: %s", SUCCEEDED(hr) ? "yes" : "no");
      v.ulVal = 1 << 16 | 2; hr = c->SetValue(&CODECAPI_AVEncVideoLTRBufferControl, &v); say("; two long-term references held for the program: %s", SUCCEEDED(hr) ? "yes" : "no"); if (FAILED(hr)) say(" (error %08lx)", (unsigned long)hr); }
    say("\n"); f[0]->ShutdownObject();
  }
  HMODULE am = LoadLibraryExA("amfrt64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), mf = LoadLibraryExA("libmfxhw64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), nv = LoadLibraryExA("nvEncodeAPI64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  say("    encoder libraries of the makers' own on this Windows:%s%s%s%s\n", am ? " AMF" : "", mf ? " Media SDK" : "", nv ? " NVENC" : "", am || mf || nv ? "" : " none in the system's folder");
  return 0;
}

// ---- the trial: 30 pictures of 1920x1080 through the card's HEVC encoder at a constant QP, the first an IDR picture and each other a P picture that refers to the one before it, whose
// reconstruction the program holds; then the stream through the card's own HEVC decoder, and each picture against its source.

struct Bits {
  uint8_t b[256]; int n = 0; Bits() { memset(b, 0, sizeof b); }
  void u(int count, uint32_t v) { for (int i = count - 1; i >= 0; i--, n++) if (v >> i & 1) b[n >> 3] |= 0x80 >> (n & 7); }
  void ue(uint32_t v) { v++; int len = 0; while (v >> (len + 1)) len++; u(len, 0); u(len + 1, v); }
  void end() { u(1, 1); while (n & 7) n++; }
};
static size_t nal(uint8_t *out, int type, const Bits &b) {   // a start code, the unit's header and its bytes with the emulation prevention
  size_t n = 0; out[n++] = 0; out[n++] = 0; out[n++] = 0; out[n++] = 1; out[n++] = (uint8_t)(type << 1); out[n++] = 1; int zeros = 0;
  for (int i = 0; i < b.n >> 3; i++) { if (zeros == 2 && b.b[i] <= 3) { out[n++] = 3; zeros = 0; } out[n++] = b.b[i]; zeros = b.b[i] ? 0 : zeros + 1; }
  return n;
}
struct Stream { UINT w, h, cw, ch; int ten; D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC c; int level, tier; };
static void tier_level(Bits &b, const Stream &s) {
  b.u(2, 0); b.u(1, s.tier); b.u(5, s.ten + 1); b.u(32, s.ten ? 0x20000000u : 0x60000000u); b.u(4, 0xb); b.u(32, 0); b.u(12, 0); b.u(8, s.level);
}
static size_t headers(uint8_t *out, const Stream &s) {   // what Direct3D 12 leaves to its caller; the driver writes the slices' headers to match them
  Bits v; v.u(4, 0); v.u(2, 3); v.u(6, 0); v.u(3, 0); v.u(1, 1); v.u(16, 0xffff); tier_level(v, s); v.u(1, 0); v.ue(1); v.ue(0); v.ue(1); v.u(6, 0); v.ue(0); v.u(1, 0); v.u(1, 0); v.end();
  Bits q; q.u(4, 0); q.u(3, 0); q.u(1, 1); tier_level(q, s); q.ue(0); q.ue(1); q.ue(s.cw); q.ue(s.ch); bool win = s.cw != s.w || s.ch != s.h; q.u(1, win);
  if (win) { q.ue(0); q.ue((s.cw - s.w) / 2); q.ue(0); q.ue((s.ch - s.h) / 2); }
  q.ue(s.ten * 2); q.ue(s.ten * 2); q.ue(4); q.u(1, 0); q.ue(1); q.ue(0); q.ue(1);
  q.ue(s.c.MinLumaCodingUnitSize); q.ue(s.c.MaxLumaCodingUnitSize - s.c.MinLumaCodingUnitSize); q.ue(s.c.MinLumaTransformUnitSize); q.ue(s.c.MaxLumaTransformUnitSize - s.c.MinLumaTransformUnitSize);
  q.ue(s.c.max_transform_hierarchy_depth_inter); q.ue(s.c.max_transform_hierarchy_depth_intra); q.u(1, 0); UINT f = s.c.ConfigurationFlags;
  q.u(1, f & D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_FLAG_USE_ASYMETRIC_MOTION_PARTITION ? 1 : 0); q.u(1, f & D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_FLAG_ENABLE_SAO_FILTER ? 1 : 0);
  q.u(1, 0); q.ue(0); q.u(1, 0); q.u(1, 0); q.u(1, 0); q.u(1, 0); q.u(1, 0); q.end();
  Bits p; p.ue(0); p.ue(0); p.u(1, 0); p.u(1, 0); p.u(3, 0); p.u(1, 0); p.u(1, 1); p.ue(0); p.ue(0); p.ue(0); p.u(1, 0); p.u(1, 0); p.u(1, 1); p.ue(0); p.ue(0); p.ue(0); p.u(1, 1); p.u(1, 0); p.u(1, 0);
  p.u(1, 0); p.u(1, 0); p.u(1, 0); p.u(1, 1); p.u(1, 1); p.u(1, 0); p.u(1, 0); p.ue(0); p.ue(0); p.u(1, 0); p.u(1, 0); p.ue(0); p.u(1, 0); p.u(1, 0); p.end();
  size_t n = nal(out, 32, v); n += nal(out + n, 33, q); return n + nal(out + n, 34, p);
}

struct Slice { int type; int kind; int poc; int refs; int first_delta; int rps_bits; };   // what the first bytes of a slice say
static bool slice_header(const uint8_t *p, size_t len, Slice &s) {
  uint8_t r[96]; size_t n = 0; int zeros = 0; memset(&s, 0, sizeof s); if (len < 4) return false;
  s.type = p[0] >> 1 & 63; for (size_t i = 2; i < len && n < sizeof r; i++) { if (zeros >= 2 && p[i] == 3) { zeros = 0; continue; } zeros = p[i] ? 0 : zeros + 1; r[n++] = p[i]; }
  size_t at = 0; bool bad = false;
  auto bit = [&]() -> uint32_t { if (at >= n * 8) { bad = true; return 0; } uint32_t v = r[at >> 3] >> (7 - (at & 7)) & 1; at++; return v; };
  auto u = [&](int c) { uint32_t v = 0; while (c--) v = v << 1 | bit(); return v; };
  auto ue = [&]() -> uint32_t { int z = 0; while (!bad && !bit()) if (++z > 31) { bad = true; break; } return bad ? 0 : (1u << z) - 1 + u(z); };
  if (!bit()) return false;                       // the whole picture is one slice
  if (s.type >= 16 && s.type <= 23) bit();
  ue(); s.kind = (int)ue(); s.first_delta = 0;
  if (s.type != 19 && s.type != 20) {
    s.poc = (int)u(8); if (bit()) return false;   // the parameter sets name no reference set, so each slice carries its own
    size_t from = at; uint32_t neg = ue(), pos = ue(); s.refs = (int)(neg + pos); if (neg > 16 || pos) return false;
    for (uint32_t i = 0; i < neg; i++) { int d = (int)ue() + 1; bit(); if (!i) s.first_delta = d; }
    s.rps_bits = (int)(at - from);
  }
  return !bad;
}

struct Gpu {   // a queue of one kind, used one submission at a time and waited for on the processor
  ID3D12Device *d; ID3D12CommandQueue *q = nullptr; ID3D12CommandAllocator *a = nullptr; ID3D12CommandList *l = nullptr; ID3D12Fence *f = nullptr; UINT64 n = 0; HANDLE e = nullptr;
  HRESULT open(ID3D12Device *dev, D3D12_COMMAND_LIST_TYPE t, REFIID iid) {
    d = dev; D3D12_COMMAND_QUEUE_DESC qd = {}; qd.Type = t; HRESULT hr; e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (FAILED(hr = d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q))) || FAILED(hr = d->CreateCommandAllocator(t, IID_PPV_ARGS(&a))) || FAILED(hr = d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f)))) return hr;
    return d->CreateCommandList(0, t, a, nullptr, iid, (void **)&l);
  }
  HRESULT run() { ID3D12CommandList *one[] = {l}; q->ExecuteCommandLists(1, one); HRESULT hr = q->Signal(f, ++n); if (FAILED(hr)) return hr; f->SetEventOnCompletion(n, e);
    return WaitForSingleObject(e, 10000) ? HRESULT_FROM_WIN32(ERROR_TIMEOUT) : d->GetDeviceRemovedReason(); }
};
static D3D12_RESOURCE_BARRIER turn(ID3D12Resource *r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b, UINT sub = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) {
  D3D12_RESOURCE_BARRIER x = {}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; x.Transition.pResource = r; x.Transition.StateBefore = a; x.Transition.StateAfter = b; x.Transition.Subresource = sub; return x;
}
static ID3D12Resource *buffer(ID3D12Device *d, UINT64 size, D3D12_HEAP_TYPE t) {
  D3D12_HEAP_PROPERTIES hp = {}; hp.Type = t; D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = size; rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1; rd.SampleDesc.Count = 1;
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; ID3D12Resource *r = nullptr;
  d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, t == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : t == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r));
  return r;
}
static ID3D12Resource *picture(ID3D12Device *d, DXGI_FORMAT f, UINT w, UINT h, UINT layers, D3D12_RESOURCE_FLAGS flags) {
  D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT; D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; rd.Width = w; rd.Height = h; rd.DepthOrArraySize = (UINT16)layers; rd.MipLevels = 1;
  rd.Format = f; rd.SampleDesc.Count = 1; rd.Flags = flags; ID3D12Resource *r = nullptr; d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)); return r;
}
static const char *step_ = "";
static int stop(HRESULT hr) { say("failed at %s (error %08lx)\n", step_, (unsigned long)hr); return 0; }
#define TRY(what, x) do { step_ = what; HRESULT hr_ = (x); if (FAILED(hr_)) return stop(hr_); } while (0)
#define NEED(what, x) do { step_ = what; if (!(x)) return stop(E_FAIL); } while (0)

// The source: slopes and a disc that move, so that a picture shown in another's place is far from its own. Values of 10 bits; 8-bit pictures take the upper 8.
static uint32_t sample(UINT x, UINT y, int n, int plane) {
  int dx = (int)x - (300 + n * 24), dy = (int)y - (plane ? 270 : 540);
  if (!plane) return dx * dx + dy * dy < 40000 ? 760 : 64 + ((x + n * 6) * 700 / 1920 + (y + n * 3) * 160 / 1080) % 860;
  return plane == 1 ? 300 + (x + n * 4) * 400 / 960 % 420 : 300 + (y * 2 + n * 4) * 400 / 1080 % 420;
}

// The stream decoded by the card's own decoder and each picture compared with its source.
static int back_again(ID3D12Device *d, const Stream &s, const uint8_t *stream, const size_t *at, const size_t *len, int count, DXGI_FORMAT format) {
  ID3D12VideoDevice *v = nullptr; TRY("the decoder", d->QueryInterface(IID_PPV_ARGS(&v))); D3D12_VIDEO_DECODE_CONFIGURATION dc = {}; dc.DecodeProfile = s.ten ? D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10 : D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN;
  D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT ds = {}; ds.Configuration = dc; ds.Width = s.cw; ds.Height = s.ch; ds.DecodeFormat = format; ds.FrameRate = {60, 1};
  if (FAILED(v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_SUPPORT, &ds, sizeof ds)) || !(ds.SupportFlags & D3D12_VIDEO_DECODE_SUPPORT_FLAG_SUPPORTED)) { say("not decoded, no HEVC decoder\n"); return 0; }
  UINT dh = ds.ConfigurationFlags & D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_HEIGHT_ALIGNMENT_MULTIPLE_32_REQUIRED ? (s.ch + 31) / 32 * 32 : s.ch; bool only = ds.ConfigurationFlags & D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_REFERENCE_ONLY_ALLOCATIONS_REQUIRED;
  D3D12_VIDEO_DECODER_DESC dd = {0, dc}; ID3D12VideoDecoder *dec = nullptr; TRY("the decoder", v->CreateVideoDecoder(&dd, IID_PPV_ARGS(&dec))); ID3D12VideoDecoderHeap *heap = nullptr;
  D3D12_VIDEO_DECODER_HEAP_DESC hd = {0, dc, s.cw, dh, format, {60, 1}, 0, 2}; TRY("the decoder's memory", v->CreateVideoDecoderHeap(&hd, IID_PPV_ARGS(&heap)));
  Gpu copy, code; TRY("the copy queue", copy.open(d, D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12GraphicsCommandList)); TRY("the decode queue", code.open(d, D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE, IID_ID3D12VideoDecodeCommandList));
  auto *cl = (ID3D12GraphicsCommandList *)copy.l; auto *dl = (ID3D12VideoDecodeCommandList *)code.l; cl->Close(); dl->Close(); const UINT64 ROOM = 8 << 20;
  // two layers of one texture, which every tier of decoder takes: the picture decoded and the one before it
  ID3D12Resource *pics = picture(d, format, s.cw, dh, 2, only ? D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE : D3D12_RESOURCE_FLAG_NONE), *out = only ? picture(d, format, s.cw, dh, 1, D3D12_RESOURCE_FLAG_NONE) : nullptr;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[2]; UINT64 total = 0; NEED("the decoder's pictures", pics && (out || !only)); D3D12_RESOURCE_DESC rd = pics->GetDesc(); rd.DepthOrArraySize = 1; rd.Flags = D3D12_RESOURCE_FLAG_NONE; d->GetCopyableFootprints(&rd, 0, 2, 0, fp, nullptr, nullptr, &total);
  ID3D12Resource *up = buffer(d, ROOM, D3D12_HEAP_TYPE_UPLOAD), *bits = buffer(d, ROOM, D3D12_HEAP_TYPE_DEFAULT), *back = buffer(d, total, D3D12_HEAP_TYPE_READBACK); NEED("the decoder's buffers", up && bits && back);
  uint8_t *pup, *pback; TRY("the decoder's buffers", up->Map(0, nullptr, (void **)&pup)); TRY("the decoder's buffers", back->Map(0, nullptr, (void **)&pback));
  double worst = 1000; int worst_at = 0, right = 0; UINT64 low = 0, all = 0; const D3D12_RESOURCE_STATES C = D3D12_RESOURCE_STATE_COMMON, R = D3D12_RESOURCE_STATE_VIDEO_DECODE_READ, X = D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE;
  for (int n = 0; n < count; n++) {
    const uint8_t *p = stream + at[n]; size_t left = len[n], skip = 0; Slice sl;
    for (;;) {   // the driver may put a parameter set or a delimiter before the slice; the slice is the last unit
      while (skip + 4 < left && !(p[skip] == 0 && p[skip + 1] == 0 && p[skip + 2] == 1)) skip++;
      if (skip + 4 >= left) { say("picture %d holds no slice\n", n); return 0; }
      if ((p[skip + 3] >> 1 & 63) < 32) break;
      skip += 3;
    }
    p += skip; left -= skip; if (!slice_header(p + 3, left - 3, sl)) { say("picture %d has a slice header not expected\n", n); return 0; }
    bool idr = sl.type == 19 || sl.type == 20; if (idr != !n || (n && (sl.kind == 2 || sl.poc != (n & 255) || sl.refs != 1 || sl.first_delta != 1))) { say("picture %d is not what was asked: unit %d, slice type %d, order %d, %d references\n", n, sl.type, sl.kind, sl.poc, sl.refs); return 0; }
    memcpy(pup, p, left); copy.a->Reset(); cl->Reset(copy.a, nullptr); D3D12_RESOURCE_BARRIER b = turn(bits, C, D3D12_RESOURCE_STATE_COPY_DEST); cl->ResourceBarrier(1, &b); cl->CopyBufferRegion(bits, 0, up, 0, (left + 255) & ~(size_t)255);
    b = turn(bits, D3D12_RESOURCE_STATE_COPY_DEST, C); cl->ResourceBarrier(1, &b); TRY("a decode's copy", cl->Close()); TRY("a decode's copy", copy.run());

    int cur = n & 1, old = 1 - cur; UINT f = s.c.ConfigurationFlags; DXVA_PicParams_HEVC pp; memset(&pp, 0, sizeof pp); int cu = 3 + s.c.MinLumaCodingUnitSize;
    pp.PicWidthInMinCbsY = (USHORT)(s.cw >> cu); pp.PicHeightInMinCbsY = (USHORT)(s.ch >> cu); pp.chroma_format_idc = 1; pp.bit_depth_luma_minus8 = pp.bit_depth_chroma_minus8 = s.ten * 2; pp.log2_max_pic_order_cnt_lsb_minus4 = 4; pp.NoPicReorderingFlag = 1;
    pp.CurrPic.Index7Bits = cur; pp.sps_max_dec_pic_buffering_minus1 = 1; pp.log2_min_luma_coding_block_size_minus3 = s.c.MinLumaCodingUnitSize; pp.log2_diff_max_min_luma_coding_block_size = s.c.MaxLumaCodingUnitSize - s.c.MinLumaCodingUnitSize;
    pp.log2_min_transform_block_size_minus2 = s.c.MinLumaTransformUnitSize; pp.log2_diff_max_min_transform_block_size = s.c.MaxLumaTransformUnitSize - s.c.MinLumaTransformUnitSize;
    pp.max_transform_hierarchy_depth_inter = s.c.max_transform_hierarchy_depth_inter; pp.max_transform_hierarchy_depth_intra = s.c.max_transform_hierarchy_depth_intra; pp.wNumBitsForShortTermRPSInSlice = (USHORT)sl.rps_bits;
    pp.amp_enabled_flag = f & D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_FLAG_USE_ASYMETRIC_MOTION_PARTITION ? 1 : 0; pp.sample_adaptive_offset_enabled_flag = f & D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_FLAG_ENABLE_SAO_FILTER ? 1 : 0;
    pp.cabac_init_present_flag = 1; pp.cu_qp_delta_enabled_flag = 1; pp.pps_slice_chroma_qp_offsets_present_flag = 1; pp.pps_loop_filter_across_slices_enabled_flag = 1; pp.IrapPicFlag = pp.IdrPicFlag = pp.IntraPicFlag = !n;
    pp.CurrPicOrderCntVal = n; memset(pp.RefPicList, 0xff, sizeof pp.RefPicList); memset(pp.RefPicSetStCurrBefore, 0xff, 8); memset(pp.RefPicSetStCurrAfter, 0xff, 8); memset(pp.RefPicSetLtCurr, 0xff, 8); pp.StatusReportFeedbackNumber = n + 1;
    if (n) { pp.RefPicList[0].bPicEntry = (UCHAR)old; pp.PicOrderCntValList[0] = n - 1; pp.RefPicSetStCurrBefore[0] = 0; }
    DXVA_Slice_HEVC_Short sc = {0, (UINT)left, 0}; ID3D12Resource *tex[2] = {pics, pics}; UINT sub[2] = {0, 1}; ID3D12VideoDecoderHeap *heaps[2] = {heap, heap};
    D3D12_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS ia = {}; ia.NumFrameArguments = 2; ia.FrameArguments[0] = {D3D12_VIDEO_DECODE_ARGUMENT_TYPE_PICTURE_PARAMETERS, sizeof pp, &pp}; ia.FrameArguments[1] = {D3D12_VIDEO_DECODE_ARGUMENT_TYPE_SLICE_CONTROL, sizeof sc, &sc};
    ia.ReferenceFrames.NumTexture2Ds = 2; ia.ReferenceFrames.ppTexture2Ds = tex; ia.ReferenceFrames.pSubresources = sub; ia.ReferenceFrames.ppHeaps = heaps; ia.CompressedBitstream.pBuffer = bits; ia.CompressedBitstream.Size = left; ia.pHeap = heap;
    D3D12_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS oa = {}; oa.pOutputTexture2D = only ? out : pics; oa.OutputSubresource = only ? 0 : cur;
    if (only) { oa.ConversionArguments.Enable = TRUE; oa.ConversionArguments.pReferenceTexture2D = pics; oa.ConversionArguments.ReferenceSubresource = cur; oa.ConversionArguments.OutputColorSpace = oa.ConversionArguments.DecodeColorSpace = DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709; }
    D3D12_RESOURCE_BARRIER g[6]; UINT ng = 0; g[ng++] = turn(bits, C, R); g[ng++] = turn(pics, C, X, cur); g[ng++] = turn(pics, C, X, cur + 2); if (n) { g[ng++] = turn(pics, C, R, old); g[ng++] = turn(pics, C, R, old + 2); } if (only) g[ng++] = turn(out, C, X);
    code.a->Reset(); dl->Reset(code.a); dl->ResourceBarrier(ng, g); dl->DecodeFrame(dec, &oa, &ia); for (UINT j = 0; j < ng; j++) { g[j].Transition.StateBefore = g[j].Transition.StateAfter; g[j].Transition.StateAfter = C; } dl->ResourceBarrier(ng, g);
    TRY("a decode", dl->Close()); TRY("a decode", code.run());

    ID3D12Resource *shown = only ? out : pics; UINT layer = only ? 0 : cur, layers = only ? 1 : 2; copy.a->Reset(); cl->Reset(copy.a, nullptr);
    for (UINT q = 0; q < 2; q++) { UINT su = layer + q * layers; D3D12_RESOURCE_BARRIER x = turn(shown, C, D3D12_RESOURCE_STATE_COPY_SOURCE, su); cl->ResourceBarrier(1, &x); D3D12_TEXTURE_COPY_LOCATION to = {}, from = {};
      to.pResource = back; to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; to.PlacedFootprint = fp[q]; from.pResource = shown; from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; from.SubresourceIndex = su; cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
      x = turn(shown, D3D12_RESOURCE_STATE_COPY_SOURCE, C, su); cl->ResourceBarrier(1, &x); }
    TRY("a decoded picture's copy", cl->Close()); TRY("a decoded picture's copy", copy.run());
    UINT64 sum = 0, seen = 0; for (int q = 0; q < 2; q++) for (UINT y = 0; y < (q ? s.h / 2 : s.h); y++) { const uint8_t *row = pback + fp[q].Offset + (UINT64)y * fp[q].Footprint.RowPitch;
      for (UINT x = 0; x < s.w; x++) { uint32_t want = q ? sample(x / 2, y, n, 1 + (x & 1)) : sample(x, y, n, 0), got = s.ten ? ((const uint16_t *)row)[x] >> 6 : row[x]; if (!s.ten) want >>= 2; else if (!q) { all++; low += (got & 3) != 0; }
        int e = (int)want - (int)got; sum += (UINT64)((INT64)e * e); seen++; } }
    double peak = s.ten ? 1023 : 255, db = sum ? 10 * log10(peak * peak * (double)seen / (double)sum) : 99; if (db < worst) { worst = db; worst_at = n; } right += db >= 34;
  }
  say("%d of %d decoded right, the worst (%d) at %.1f dB", right, count, worst_at, worst); if (s.ten) say(", %.0f%% of its luma between 8-bit values", all ? (double)low * 100 / (double)all : 0); say("\n");
  return 0;
}

static int trial(UINT i, int ten) {
  const Kind &k = KINDS[2 + ten]; const UINT W = 1920, H = 1080; const int N = 30;
  say("  %-13s 1920x1080, 1 IDR and %d P pictures, constant QP: ", k.name, N - 1);
  IDXGIAdapter1 *ad = adapter(i); ID3D12Device *d = nullptr; if (!ad) return 1; TRY("the device", D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)));
  ID3D12VideoDevice3 *v = nullptr; if (FAILED(d->QueryInterface(IID_PPV_ARGS(&v)))) { say("not tried, no encoder interface\n"); return 0; }
  static Table t; static Asked a; Found got = {}; ask(v, 2 + ten, t, a, &got);
  if (!got.flags) { say("not tried, not listed\n"); return 0; }
  UINT block = got.limits.SubregionBlockPixelsSize ? got.limits.SubregionBlockPixelsSize : 8u << a.c265.MaxLumaCodingUnitSize;
  D3D12_VIDEO_ENCODER_LEVEL_TIER_CONSTRAINTS_HEVC lt = got.level; static const int IDC[] = {30, 60, 63, 90, 93, 120, 123, 150, 153, 156, 180, 183, 186};
  Stream s = {W, H, (W + block - 1) / block * block, (H + block - 1) / block * block, ten, a.c265, IDC[lt.Level], lt.Tier}; uint8_t head[600]; size_t nhead = headers(head, s);
  D3D12_VIDEO_ENCODER_LEVEL_SETTING level = {}; level.DataSize = sizeof lt; level.pHEVCLevelSetting = &lt; D3D12_VIDEO_ENCODER_PICTURE_RESOLUTION_DESC size = {W, H};

  D3D12_VIDEO_ENCODER_DESC ed = {}; ed.EncodeCodec = k.codec; ed.EncodeProfile = a.profile; ed.InputFormat = k.format; ed.CodecConfiguration = a.config; ID3D12VideoEncoder *enc = nullptr;
  TRY("the encoder", v->CreateVideoEncoder(&ed, IID_PPV_ARGS(&enc)));
  D3D12_VIDEO_ENCODER_HEAP_DESC hd = {}; hd.EncodeCodec = k.codec; hd.EncodeProfile = a.profile; hd.EncodeLevel = level; hd.ResolutionsListCount = 1; hd.pResolutionList = &size; ID3D12VideoEncoderHeap *heap = nullptr;
  TRY("the encoder's memory", v->CreateVideoEncoderHeap(&hd, IID_PPV_ARGS(&heap)));
  D3D12_FEATURE_DATA_VIDEO_ENCODER_RESOURCE_REQUIREMENTS rr = {}; rr.Codec = k.codec; rr.Profile = a.profile; rr.InputFormat = k.format; rr.PictureTargetResolution = size;
  TRY("the encoder's sizes", v->CheckFeatureSupport(D3D12_FEATURE_VIDEO_ENCODER_RESOURCE_REQUIREMENTS, &rr, sizeof rr)); NEED("the encoder's sizes", rr.IsSupported);

  Gpu copy, code; TRY("the copy queue", copy.open(d, D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12GraphicsCommandList)); TRY("the encode queue", code.open(d, D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE, IID_ID3D12VideoEncodeCommandList2));
  auto *cl = (ID3D12GraphicsCommandList *)copy.l; auto *el = (ID3D12VideoEncodeCommandList2 *)code.l; cl->Close(); el->Close();
  bool array = got.flags & D3D12_VIDEO_ENCODER_SUPPORT_FLAG_RECONSTRUCTED_FRAMES_REQUIRE_TEXTURE_ARRAYS; const UINT64 ROOM = 8 << 20;
  D3D12_RESOURCE_FLAGS only = D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE; ID3D12Resource *in = picture(d, k.format, W, H, 1, D3D12_RESOURCE_FLAG_NONE), *ref[2];
  ref[0] = picture(d, k.format, W, H, array ? 2 : 1, only); ref[1] = array ? ref[0] : picture(d, k.format, W, H, 1, only);
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[2]; UINT64 total = 0; D3D12_RESOURCE_DESC ind = in ? in->GetDesc() : D3D12_RESOURCE_DESC{}; NEED("the pictures", in && ref[0] && ref[1]); d->GetCopyableFootprints(&ind, 0, 2, 0, fp, nullptr, nullptr, &total);
  ID3D12Resource *up = buffer(d, total, D3D12_HEAP_TYPE_UPLOAD), *bits = buffer(d, ROOM, D3D12_HEAP_TYPE_DEFAULT), *meta = buffer(d, rr.MaxEncoderOutputMetadataBufferSize + 65536, D3D12_HEAP_TYPE_DEFAULT),
    *told = buffer(d, 65536, D3D12_HEAP_TYPE_DEFAULT), *back = buffer(d, ROOM + 65536, D3D12_HEAP_TYPE_READBACK); NEED("the buffers", up && bits && meta && told && back);
  uint8_t *pup, *pback; TRY("the buffers", up->Map(0, nullptr, (void **)&pup)); TRY("the buffers", back->Map(0, nullptr, (void **)&pback));
  auto fill = [&](int n) { for (int p = 0; p < 2; p++) for (UINT y = 0; y < (p ? H / 2 : H); y++) { uint8_t *row = pup + fp[p].Offset + (UINT64)y * fp[p].Footprint.RowPitch;
    for (UINT x = 0; x < W; x++) { uint32_t s10 = p ? sample(x / 2, y, n, 1 + (x & 1)) : sample(x, y, n, 0); if (ten) ((uint16_t *)row)[x] = (uint16_t)(s10 << 6); else row[x] = (uint8_t)(s10 >> 2); } } };
  // each unit of the stream, for the decoder and for a look outside
  uint8_t *stream = (uint8_t *)malloc(ROOM * 2); size_t used = 0, at[N], len[N]; double ms = 0; LARGE_INTEGER hz, t0, t1; QueryPerformanceFrequency(&hz); NEED("memory", stream);

  for (int n = 0; n < N; n++) {
    fill(n); copy.a->Reset(); cl->Reset(copy.a, nullptr); D3D12_RESOURCE_BARRIER b = turn(in, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST); cl->ResourceBarrier(1, &b);
    for (UINT p = 0; p < 2; p++) { D3D12_TEXTURE_COPY_LOCATION to = {}, from = {}; to.pResource = in; to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; to.SubresourceIndex = p; from.pResource = up; from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      from.PlacedFootprint = fp[p]; cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr); }
    b = turn(in, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON); cl->ResourceBarrier(1, &b); TRY("a picture's copy", cl->Close()); TRY("a picture's copy", copy.run());

    const D3D12_RESOURCE_STATES C = D3D12_RESOURCE_STATE_COMMON, R = D3D12_RESOURCE_STATE_VIDEO_ENCODE_READ, X = D3D12_RESOURCE_STATE_VIDEO_ENCODE_WRITE; int cur = n & 1, old = 1 - cur; D3D12_RESOURCE_BARRIER g[8]; UINT ng = 0;
    g[ng++] = turn(in, C, R); g[ng++] = turn(bits, C, X); g[ng++] = turn(meta, C, X);
    if (array) { g[ng++] = turn(ref[0], C, X, cur); g[ng++] = turn(ref[0], C, X, cur + 2); if (n) { g[ng++] = turn(ref[0], C, R, old); g[ng++] = turn(ref[0], C, R, old + 2); } }
    else { g[ng++] = turn(ref[cur], C, X); if (n) g[ng++] = turn(ref[old], C, R); }
    code.a->Reset(); el->Reset(code.a); el->ResourceBarrier(ng, g);
    UINT zero = 0, sub = old; ID3D12Resource *before = ref[old]; D3D12_VIDEO_ENCODER_REFERENCE_PICTURE_DESCRIPTOR_HEVC rd = {0, TRUE, FALSE, (UINT)(n - 1), 0}; D3D12_VIDEO_ENCODER_PICTURE_CONTROL_CODEC_DATA_HEVC pc = {};
    pc.FrameType = n ? D3D12_VIDEO_ENCODER_FRAME_TYPE_HEVC_P_FRAME : D3D12_VIDEO_ENCODER_FRAME_TYPE_HEVC_IDR_FRAME; pc.PictureOrderCountNumber = n;
    if (n) { pc.List0ReferenceFramesCount = 1; pc.pList0ReferenceFrames = &zero; pc.ReferenceFramesReconPictureDescriptorsCount = 1; pc.pReferenceFramesReconPictureDescriptors = &rd; }
    D3D12_VIDEO_ENCODER_ENCODEFRAME_INPUT_ARGUMENTS ia = {}; ia.SequenceControlDesc.RateControl = a.rate; ia.SequenceControlDesc.PictureTargetResolution = size; ia.SequenceControlDesc.CodecGopSequence = a.gop;
    ia.PictureControlDesc.Flags = D3D12_VIDEO_ENCODER_PICTURE_CONTROL_FLAG_USED_AS_REFERENCE_PICTURE; ia.PictureControlDesc.PictureControlCodecData.DataSize = sizeof pc; ia.PictureControlDesc.PictureControlCodecData.pHEVCPicData = &pc;
    if (n) { ia.PictureControlDesc.ReferenceFrames.NumTexture2Ds = 1; ia.PictureControlDesc.ReferenceFrames.ppTexture2Ds = &before; ia.PictureControlDesc.ReferenceFrames.pSubresources = array ? &sub : nullptr; }
    ia.pInputFrame = in; ia.CurrentFrameBitstreamMetadataSize = n ? 0 : (UINT)nhead;
    D3D12_VIDEO_ENCODER_ENCODEFRAME_OUTPUT_ARGUMENTS oa = {}; oa.Bitstream.pBuffer = bits; oa.ReconstructedPicture.pReconstructedPicture = ref[cur]; oa.ReconstructedPicture.ReconstructedPictureSubresource = array ? cur : 0; oa.EncoderOutputMetadata.pBuffer = meta;
    el->EncodeFrame(enc, heap, &ia, &oa);
    D3D12_RESOURCE_BARRIER m[] = {turn(meta, X, R), turn(told, C, X)}; el->ResourceBarrier(2, m);
    D3D12_VIDEO_ENCODER_RESOLVE_METADATA_INPUT_ARGUMENTS ri = {k.codec, a.profile, k.format, size, {meta, 0}}; D3D12_VIDEO_ENCODER_RESOLVE_METADATA_OUTPUT_ARGUMENTS ro = {{told, 0}}; el->ResolveEncoderOutputMetadata(&ri, &ro);
    for (UINT j = 0; j < ng; j++) { D3D12_RESOURCE_STATES s0 = g[j].Transition.StateAfter; g[j].Transition.StateBefore = g[j].Transition.pResource == meta ? R : s0; g[j].Transition.StateAfter = C; }
    el->ResourceBarrier(ng, g); D3D12_RESOURCE_BARRIER tb = turn(told, X, C); el->ResourceBarrier(1, &tb);
    TRY("an encode", el->Close()); QueryPerformanceCounter(&t0); TRY("an encode", code.run()); QueryPerformanceCounter(&t1); if (n) ms += (double)(t1.QuadPart - t0.QuadPart) * 1000 / (double)hz.QuadPart;

    copy.a->Reset(); cl->Reset(copy.a, nullptr); D3D12_RESOURCE_BARRIER s2[] = {turn(bits, C, D3D12_RESOURCE_STATE_COPY_SOURCE), turn(told, C, D3D12_RESOURCE_STATE_COPY_SOURCE)}; cl->ResourceBarrier(2, s2);
    cl->CopyBufferRegion(back, 0, told, 0, 65536); cl->CopyBufferRegion(back, 65536, bits, 0, ROOM); for (auto &x : s2) { x.Transition.StateBefore = x.Transition.StateAfter; x.Transition.StateAfter = C; } cl->ResourceBarrier(2, s2);
    TRY("a coded picture's copy", cl->Close()); TRY("a coded picture's copy", copy.run());
    auto *o = (const D3D12_VIDEO_ENCODER_OUTPUT_METADATA *)pback; auto *part = (const D3D12_VIDEO_ENCODER_FRAME_SUBREGION_METADATA *)(o + 1);
    if (o->EncodeErrorFlags || !o->EncodedBitstreamWrittenBytesCount || o->WrittenSubregionsCount != 1 || part->bSize > ROOM || part->bStartOffset >= part->bSize) {
      say("picture %d not coded: error 0x%llx, %llu bytes, %llu slices\n", n, (unsigned long long)o->EncodeErrorFlags, (unsigned long long)o->EncodedBitstreamWrittenBytesCount, (unsigned long long)o->WrittenSubregionsCount); return 0; }
    if (!n) { memcpy(stream, head, nhead); used = nhead; }
    NEED("the stream's room", used + part->bSize < ROOM * 2); at[n] = used; len[n] = (size_t)(part->bSize - part->bStartOffset); memcpy(stream + used, pback + 65536 + part->bStartOffset, len[n]); used += len[n];
  }
  say("%d coded in %.1f ms each, %.1f Mbit/s at 60; ", N, ms / (N - 1), (double)used * 8 * 60 / N / 1e6);
  if (const char *keep = getenv("ENCPROBE_KEEP")) { char name[600]; snprintf(name, sizeof name, "%s-%u-%s.h265", keep, i, ten ? "main10" : "main"); if (FILE *f = fopen(name, "wb")) { fwrite(stream, 1, used, f); fclose(f); } }
  return back_again(d, s, stream, at, len, N, k.format);
}

// ---- the parent: a process for each check

static int child(const wchar_t *what, UINT i) {
  wchar_t self[1024], line[1200]; DWORD n = GetModuleFileNameW(nullptr, self, 1024); if (!n || n >= 1024) return 1;
  _snwprintf(line, 1200, L"\"%ls\" --%ls %u", self, what, i); STARTUPINFOW si = {}; si.cb = sizeof si; PROCESS_INFORMATION pi; fflush(stdout);
  if (!CreateProcessW(self, line, nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) { say("  this check could not be started (%lu)\n", GetLastError()); return 1; }
  DWORD code = 0, w = WaitForSingleObject(pi.hProcess, 60000); if (w == WAIT_TIMEOUT) { TerminateProcess(pi.hProcess, 99); WaitForSingleObject(pi.hProcess, 5000); }
  GetExitCodeProcess(pi.hProcess, &code); CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
  if (w == WAIT_TIMEOUT) say("\n  this check was ended after 60 s without an answer\n"); else if (code) say("\n  this check was ended by an error in the driver (0x%lx)\n", code);
  return (int)code;
}

int main(int argc, char **argv) {
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
  bool trials = !(argc == 2 && !strcmp(argv[1], "--no-trial"));
  if (argc == 3) { UINT i = (UINT)atoi(argv[2]); return !strcmp(argv[1], "--list") ? list(i) : !strcmp(argv[1], "--share") ? share(i) : !strcmp(argv[1], "--video") ? video(i) : !strcmp(argv[1], "--media") ? media(i) : !strcmp(argv[1], "--main") ? trial(i, 0) : !strcmp(argv[1], "--main10") ? trial(i, 1) : 1; }
  DWORD ids[2]; bool own = GetConsoleProcessList(ids, 2) == 1;   // started by a double click: the window would close with the program
  OSVERSIONINFOW os = {sizeof os}; typedef LONG(WINAPI * Get)(OSVERSIONINFOW *); HMODULE nt = GetModuleHandleA("ntdll.dll"); if (Get g = nt ? (Get)(void *)GetProcAddress(nt, "RtlGetVersion") : nullptr) g(&os);
  wchar_t txt[1024]; DWORD tn = GetModuleFileNameW(nullptr, txt, 1000); wchar_t *dot = tn && tn < 1000 ? wcsrchr(txt, L'.') : nullptr; bool kept = false;
  if (dot) { wcscpy(dot, L".txt"); if (FILE *t = _wfopen(txt, L"wb")) { fclose(t); kept = _wputenv_s(L"ENCPROBE_TXT", txt) == 0; } }
  say("encprobe 2: what each graphics card's driver encodes\nWindows %lu.%lu.%lu\n", os.dwMajorVersion, os.dwMinorVersion, os.dwBuildNumber);
  int cards = 0;
  for (UINT i = 0; i < 16; i++) {
    IDXGIAdapter1 *a = adapter(i); if (!a) break;
    DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d); if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { a->Release(); continue; }
    char name[256] = ""; WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, sizeof name - 1, nullptr, nullptr); LARGE_INTEGER v = {}; a->CheckInterfaceSupport(IID_IDXGIDevice, &v); cards++;
    say("\n== %s, %04x:%04x, driver %u.%u.%u.%u\n", name, d.VendorId, d.DeviceId, HIWORD(v.HighPart), LOWORD(v.HighPart), HIWORD(v.LowPart), LOWORD(v.LowPart)); a->Release();
    child(L"list", i); child(L"share", i); child(L"video", i); child(L"media", i);
    if (trials) { say("\n  HEVC encoded through Direct3D 12 and decoded back\n"); child(L"main", i); child(L"main10", i); }
  }
  say(cards ? "\nDone: %d card%s.\n" : "\nNo graphics card with a driver of its own was found.\n", cards, cards == 1 ? "" : "s");
  if (kept) wprintf(L"The result is in the text file beside this program: %ls\n", wcsrchr(txt, L'\\') ? wcsrchr(txt, L'\\') + 1 : txt); else printf("No text file could be written beside this program: copy the text above.\n");
  if (own) { printf("Press Enter to close this window."); fflush(stdout); getchar(); }
  return cards ? 0 : 1;
}
