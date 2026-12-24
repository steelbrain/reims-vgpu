// The requests an adapter's interface answers on macOS 13, 12 and 11, by their numbers: on these
// releases they come to the controller, in one method (IO80211Controller::apple80211Request), and
// not each in a slot of its own. The numbers are macOS 14's, which a guest has yet to show for these.
// What the first word says is told in Requests.h; one that is not here is not supported.

#pragma once

#include <stdint.h>

struct apple80211_abort_scan;
struct apple80211_ap_ie_data;
struct apple80211_assoc_data;
struct apple80211_assoc_status_data;
struct apple80211_authtype_data;
struct apple80211_bssid_data;
struct apple80211_channel_data;
struct apple80211_disassoc_data;
struct apple80211_feature_flags;
struct apple80211_guard_interval_data;
struct apple80211_hw_mac_address;
struct apple80211_link_changed_event_data;
struct apple80211_mcs_data;
struct apple80211_mcs_vht_data;
struct apple80211_noise_data;
struct apple80211_opmode_data;
struct apple80211_phymode_data;
struct apple80211_powersave_data;
struct apple80211_rate_data;
struct apple80211_rsn_ie_data;
struct apple80211_rssi_data;
struct apple80211_scan_data;
struct apple80211_scan_result;
struct apple80211_set_mac_address;
struct apple80211_ssid_data;
struct apple80211_state_data;
struct apple80211_sup_channel_data;
struct apple80211_usb_host_notification_data;

#define RWLN_NUMBERED(X)                                                                           \
	X(ANSWER, getSSID, apple80211_ssid_data *, 0x1) \
	X(ANSWER, getAUTH_TYPE, apple80211_authtype_data *, 0x2) \
	X(ANSWER, getCHANNEL, apple80211_channel_data *, 0x4) \
	X(ANSWER, getPOWERSAVE, apple80211_powersave_data *, 0x5) \
	X(ANSWER, getRATE, apple80211_rate_data *, 0x8) \
	X(ANSWER, getBSSID, apple80211_bssid_data *, 0x9) \
	X(ANSWER, getSCAN_RESULT, apple80211_scan_result *, 0xb) \
	X(ANSWER, getSTATE, apple80211_state_data *, 0xd) \
	X(ANSWER, getPHY_MODE, apple80211_phymode_data *, 0xe) \
	X(ANSWER, getOP_MODE, apple80211_opmode_data *, 0xf) \
	X(ANSWER, getRSSI, apple80211_rssi_data *, 0x10) \
	X(ANSWER, getNOISE, apple80211_noise_data *, 0x11) \
	X(ANSWER, getSUPPORTED_CHANNELS, apple80211_sup_channel_data *, 0x1b) \
	X(ANSWER, getRSN_IE, apple80211_rsn_ie_data *, 0x2e) \
	X(ANSWER, getAP_IE_LIST, apple80211_ap_ie_data *, 0x30) \
	X(ANSWER, getASSOCIATION_STATUS, apple80211_assoc_status_data *, 0x32) \
	X(ANSWER, getGUARD_INTERVAL, apple80211_guard_interval_data *, 0x37) \
	X(ANSWER, getMCS, apple80211_mcs_data *, 0x39) \
	X(ANSWER, getCURRENT_NETWORK, apple80211_scan_result *, 0x67) \
	X(ANSWER, getLINK_CHANGED_EVENT_DATA, apple80211_link_changed_event_data *, 0x9c) \
	X(ANSWER, getMCS_VHT, apple80211_mcs_vht_data *, 0xc3) \
	X(ANSWER, getHW_SUPPORTED_CHANNELS, apple80211_sup_channel_data *, 0xfe) \
	X(ANSWER, getHW_ADDR, apple80211_hw_mac_address *, 0x167) \
	X(ANSWER, setSCAN_REQ, apple80211_scan_data *, 0xa) \
	X(ANSWER, setASSOCIATE, apple80211_assoc_data *, 0x14) \
	X(ANSWER, setDISASSOCIATE, apple80211_disassoc_data *, 0x16) \
	X(ANSWER, setSCANCACHE_CLEAR, void *, 0x5a) \
	X(ACCEPT, setUSB_HOST_NOTIFICATION, apple80211_usb_host_notification_data *, 0x16b) \
	X(ANSWER, setSET_MAC_ADDRESS, apple80211_set_mac_address *, 0x170) \
	X(ANSWER, setABORT_SCAN, apple80211_abort_scan *, 0x17e) \
	X(ACCEPT, setOS_FEATURE_FLAGS, apple80211_feature_flags *, 0x1d5)

#define RWLN_REQUESTS(X)                                                                           \
	X(ANSWER, getSSID, apple80211_ssid_data *) \
	X(ANSWER, getAUTH_TYPE, apple80211_authtype_data *) \
	X(ANSWER, getCHANNEL, apple80211_channel_data *) \
	X(ANSWER, getPOWERSAVE, apple80211_powersave_data *) \
	X(ANSWER, getRATE, apple80211_rate_data *) \
	X(ANSWER, getBSSID, apple80211_bssid_data *) \
	X(ANSWER, getSCAN_RESULT, apple80211_scan_result *) \
	X(ANSWER, getSTATE, apple80211_state_data *) \
	X(ANSWER, getPHY_MODE, apple80211_phymode_data *) \
	X(ANSWER, getOP_MODE, apple80211_opmode_data *) \
	X(ANSWER, getRSSI, apple80211_rssi_data *) \
	X(ANSWER, getNOISE, apple80211_noise_data *) \
	X(ANSWER, getSUPPORTED_CHANNELS, apple80211_sup_channel_data *) \
	X(ANSWER, getRSN_IE, apple80211_rsn_ie_data *) \
	X(ANSWER, getAP_IE_LIST, apple80211_ap_ie_data *) \
	X(ANSWER, getASSOCIATION_STATUS, apple80211_assoc_status_data *) \
	X(ANSWER, getGUARD_INTERVAL, apple80211_guard_interval_data *) \
	X(ANSWER, getMCS, apple80211_mcs_data *) \
	X(ANSWER, getCURRENT_NETWORK, apple80211_scan_result *) \
	X(ANSWER, getLINK_CHANGED_EVENT_DATA, apple80211_link_changed_event_data *) \
	X(ANSWER, getMCS_VHT, apple80211_mcs_vht_data *) \
	X(ANSWER, getHW_SUPPORTED_CHANNELS, apple80211_sup_channel_data *) \
	X(ANSWER, getHW_ADDR, apple80211_hw_mac_address *) \
	X(ANSWER, setSCAN_REQ, apple80211_scan_data *) \
	X(ANSWER, setASSOCIATE, apple80211_assoc_data *) \
	X(ANSWER, setDISASSOCIATE, apple80211_disassoc_data *) \
	X(ANSWER, setSCANCACHE_CLEAR, void *) \
	X(ACCEPT, setUSB_HOST_NOTIFICATION, apple80211_usb_host_notification_data *) \
	X(ANSWER, setSET_MAC_ADDRESS, apple80211_set_mac_address *) \
	X(ANSWER, setABORT_SCAN, apple80211_abort_scan *) \
	X(ACCEPT, setOS_FEATURE_FLAGS, apple80211_feature_flags *)

