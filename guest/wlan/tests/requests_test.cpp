// The requests the family makes of an adapter's interface (abi/Requests.h): how many there are, and
// the slot of the first and the last of each run of them. The kernel's vtable leaves these slots
// unnamed, so nothing in a guest could tell a request that slipped into its neighbour's.
#include <cstring>

#include "abi/Requests.h"
#include "abi/RequestsAwdl.h"
#include "check.hpp"

namespace {

const char *const kNames[] = {
#define RWLN_NAME(kind, method, argument) #method,
    RWLN_REQUESTS(RWLN_NAME)
#undef RWLN_NAME
};

// Slots counted from the first method, two fewer than from the vtable's first word: of the x86-64
// kernels of 26 and 15, and of the arm64 one of 27.
struct Place {
	const char *method;
	uint32_t in26, in15, in27; // 0: the release has no such request
};
#if RWLN_MACOS >= 15
constexpr uint32_t kFirst26 = 469, kFirst15 = 465, kFirst27 = 484;
constexpr uint32_t kFirst = RWLN_MACOS == 27 ? kFirst27 : RWLN_MACOS == 26 ? kFirst26 : kFirst15;
constexpr uint32_t kCount = RWLN_MACOS == 27 ? 206 : RWLN_MACOS == 26 ? 199 : 190;
constexpr uint32_t in(const Place &place)
{
	return RWLN_MACOS == 27 ? place.in27 : RWLN_MACOS == 26 ? place.in26 : place.in15;
}
const Place kPlaces[] = {
    {"getCHANNEL", 469, 465, 484},
    {"getSIB_COEX_STATUS", 530, 526, 545},
    {"getWIFI_BT_5G_POLICY", 0, 527, 0},
    {"getWCL_EXTENDED_BSS_INFO", 531, 528, 546},
    {"getSYSTEM_SLEEP_CONFIG", 538, 535, 553},
    {"getSMARTCCA_OPMODE", 539, 0, 554},
    {"getPOWERTABLE_VERSION", 545, 0, 560},
    {"setCIPHER_KEY", 546, 536, 566},
    {"setSENSING_DISABLE", 589, 579, 0},
    {"set6G_MODE", 0, 580, 0},
    {"setWCL_LEAVE_NETWORK", 590, 581, 609},
    {"setWCL_JOIN_ABORT", 599, 590, 618},
    {"setWCL_SCAN_REQ", 601, 592, 620},
    {"setWCL_ASSOCIATE", 602, 593, 621},
    {"setVIRTUAL_IF_CREATE", 556, 546, 576},
    {"setVOICE_IND_STATE", 606, 597, 625},
    {"setWCL_LINK_STATE_UPDATE", 0, 598, 0},
    {"setRSN_XE", 607, 599, 626},
    {"setWIFI_BT_5G_POLICY", 0, 600, 0},
    {"setMWS_ACCESSORY_POWER_LIMIT_WIFI_ENH", 608, 654, 627},
    {"setWCL_ULOFDMA_STATE", 609, 601, 628},
    {"setSDB_ENABLE", 661, 653, 681},
    {"setBTCOEX_EXT_PROFILE", 662, 0, 682},
    {"setMITIGATE_INTERFERENCE", 667, 0, 0},
    {"getTIMESYNC_INFO", 520, 516, 535},
    {"getSENSING_CONFIG", 0, 0, 536},
    {"getSENSING_DATA", 521, 517, 537},
    {"getWCL_LOW_LATENCY_INFO", 523, 519, 0},
    {"getMCS_HE", 0, 0, 561},
    {"getCSI_FIRMWARE_STATS", 0, 0, 565},
    {"setSET_WIFI_ASSERTION_STATE", 586, 576, 0},
    {"setREALTIME_QOS_MSCS", 587, 577, 606},
    {"setSENSING_CONFIG", 0, 0, 607},
    {"setSENSING_ENABLE", 588, 578, 608},
    {"setVIRTUAL_IF_STATE", 0, 0, 653},
    {"setTX_MODE_CONFIG", 666, 0, 686},
    {"setELNA_POWER_GAIN", 0, 0, 687},
    {"setBW_CHANGE", 0, 0, 688},
    {"setRC2_BT_COEX_PARAM", 0, 0, 689},
};
#elif RWLN_MACOS >= 14
struct Place14 {
	const char *method;
	uint32_t slot;
};
constexpr uint32_t kFirst = 451, kCount = 231;
constexpr uint32_t in(const Place14 &place) { return place.slot; }
const Place14 kPlaces[] = {
    {"getSSID", 451},
    {"getBSSID", 457},
    {"getSCAN_RESULT", 458},
    {"getSTATE", 459},
    {"getRSSI", 462},
    {"getSUPPORTED_CHANNELS", 464},
    {"getMCS_VHT", 491},
    {"getHW_ADDR", 527},
    {"getBLOCKED_BANDS", 564},
    {"setSSID", 565},
    {"setSCAN_REQ", 572},
    {"setASSOCIATE", 573},
    {"setDISASSOCIATE", 574},
    {"setSCANCACHE_CLEAR", 592},
    {"setABORT_SCAN", 633},
    {"setWCL_ASSOCIATE", 660},
    {"setOS_FEATURE_FLAGS", 672},
    {"setBLOCKED_BANDS", 681},
};
#endif

#if RWLN_SKYWALK
// The AWDL interface's, from slot 505 on in macOS 26.
const char *const kAwdlNames[] = {
#define RWLN_NAME(kind, method, argument) #method,
    RWLN_AWDL_REQUESTS(RWLN_NAME)
#undef RWLN_NAME
};
constexpr uint32_t kAwdlFirst = 505;
struct AwdlPlace {
	const char *method;
	uint32_t slot;
};
const AwdlPlace kAwdlPlaces[] = {
    {"getSSID", 505},
    {"getAWDL_SYNC_PARAMS", 509},
    {"getAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE", 514},
    {"getAWDL_SYNC_STATE", 517},
    {"getAWDL_ELECTION_PARAMS", 520},
    {"getLLW_PARAMS", 531},
    {"setSSID", 532},
    {"setAWDL_SYNC_ENABLED", 535},
    {"setAWDL_BSSID", 538},
    {"setAWDL_SYNC_STATE", 542},
    {"setAWDL_OOB_REQUEST", 546},
    {"setAWDL_SYNC_FRAME_TEMPLATE", 547},
    {"setAWDL_ELECTION_PARAMS", 548},
    {"setAWDL_OOB_AUTO_REQUEST", 555},
    {"setCOMPANION_SKYWALK_IF_CREATE", 560},
    {"setAWDL_RTG_PEER_STATS_CONFIG", 567},
};

uint32_t slotOf(const char *method)
{
	uint32_t found = 0;
	for (uint32_t i = 0; i < kRwlnRequests; i++) {
		if (std::strcmp(kNames[i], method) != 0)
			continue;
		check(found == 0, "a request is there once");
		found = kFirst + i;
	}
	return found;
}
#else
// macOS 13, 12 and 11 name a request by its number, whose table is the one the kext answers by.
struct Number {
	const char *method;
	uint32_t number;
};
const Number kNumbers[] = {
#define RWLN_NUMBER(kind, method, argument, number) {#method, number},
    RWLN_NUMBERED(RWLN_NUMBER)
#undef RWLN_NUMBER
};
const Number kAwdlNumbers[] = {
#define RWLN_NUMBER(kind, method, argument, number, size) {#method, number},
    RWLN_AWDL_NUMBERED(RWLN_NUMBER)
#undef RWLN_NUMBER
};
#endif

} // namespace

int main()
{
#if RWLN_SKYWALK
	check(kRwlnRequests == kCount, "how many requests there are");
	for (const auto &place : kPlaces)
		check(slotOf(place.method) == in(place), place.method);
#else
	constexpr uint32_t kCount = sizeof(kNumbers) / sizeof(kNumbers[0]);
	check(kRwlnRequests == kCount, "each request has a number");
	for (uint32_t i = 0; i < kCount && i < kRwlnRequests; i++) {
		check(std::strcmp(kNames[i], kNumbers[i].method) == 0, kNumbers[i].method);
		for (uint32_t j = 0; j < i; j++)
			check(kNumbers[i].number != kNumbers[j].number || kNames[i][0] != kNames[j][0],
			      "no number stands for two requests");
	}
#endif
#if RWLN_SKYWALK
	check(kRwlnAwdlRequests == (RWLN_MACOS >= 15 ? 63 : 62), "how many requests AWDL has");
	for (const auto &place : kAwdlPlaces) {
		// The last on macOS 26 and 15 follows one that 14 lacks.
		const uint32_t at = place.slot - kAwdlFirst - (RWLN_MACOS < 15 && place.slot == 567);
		check(std::strcmp(kAwdlNames[at], place.method) == 0, place.method);
	}
#else
	check(kRwlnAwdlRequests == sizeof(kAwdlNumbers) / sizeof(kAwdlNumbers[0]), "each of AWDL's has a number");
	for (const Number &one : kAwdlNumbers)
		for (const Number &other : kAwdlNumbers)
			check(&one == &other || one.number != other.number || one.method[0] != other.method[0],
			      "no number stands for two of AWDL's requests");
#endif
	std::printf("requests_test: OK (%d checks)\n", checks);
	return 0;
}
