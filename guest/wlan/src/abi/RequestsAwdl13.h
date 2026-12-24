// The requests macOS makes of an adapter's AWDL interface on macOS 13, 12 and 11, by their numbers: on
// these they come to the controller, in one method (IO80211Controller::apple80211VirtualRequest),
// and not each in a slot of its own. The numbers and the blocks are macOS 15's.
//
// Each has what ReimsWlanAwdl does with it, as RequestsAwdl.h tells, its method, its block, its
// number and how much of the block is read or written: nothing of one that is only accepted. One
// that is not here is not supported, which macOS carries on from.
//
// Nothing here needs the kernel, so the native tests read it (../../tests/requests_test.cpp).

#pragma once

#include <stdint.h>

struct apple80211_awdl_af_tx_mode;
struct apple80211_awdl_bssid;
struct apple80211_awdl_dfsp_ucsa_config;
struct apple80211_awdl_election_id;
struct apple80211_awdl_election_metric;
struct apple80211_awdl_election_params;
struct apple80211_awdl_election_rssi_thresholds;
struct apple80211_awdl_extension_state_machine_parameter;
struct apple80211_awdl_master_channel;
struct apple80211_awdl_min_rate;
struct apple80211_awdl_oob_request;
struct apple80211_awdl_peer_traffic_registration;
struct apple80211_awdl_presence_mode;
struct apple80211_awdl_secondary_master_channel;
struct apple80211_awdl_sync_channel_sequence;
struct apple80211_awdl_sync_enabled;
struct apple80211_awdl_sync_frame_template;
struct apple80211_awdl_sync_params;
struct apple80211_awdl_sync_state;
struct apple80211_channel_data;
struct apple80211_channels_info;
struct apple80211_ht_capability;
struct apple80211_peer_cache_control;
struct apple80211_ssid_data;
struct apple80211_sup_channel_data;
struct apple80211_vht_capability;
struct awdl_peer_advert_add;

// clang-format off
#define RWLN_AWDL_TABLE(E, X) \
	E(X, ANSWER, getSUPPORTED_CHANNELS, apple80211_sup_channel_data *, 0x1b, 0x1d0) \
	E(X, ANSWER, getAWDL_SYNC_ENABLED, apple80211_awdl_sync_enabled *, 0x75, 0x0c) \
	E(X, ANSWER, getAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE, apple80211_awdl_sync_channel_sequence *, 0x81, 0x190) \
	E(X, ANSWER, getAWDL_MASTER_CHANNEL, apple80211_awdl_master_channel *, 0x84, 0x08) \
	E(X, ANSWER, getAWDL_SYNC_STATE, apple80211_awdl_sync_state *, 0x86, 0x18) \
	E(X, ANSWER, getHT_CAPABILITY, apple80211_ht_capability *, 0x9a, 0x20) \
	E(X, ANSWER, getAWDL_ELECTION_PARAMS, apple80211_awdl_election_params *, 0x9b, 0x24) \
	E(X, ANSWER, getCHANNELS_INFO, apple80211_channels_info *, 0xcf, (RWLN_MACOS >= 13 ? 0x1a9c : 0x80c)) \
	E(X, ANSWER, getVHT_CAPABILITY, apple80211_vht_capability *, 0xd6, 0x14) \
	E(X, ACCEPT, setSSID, apple80211_ssid_data *, 0x01, 0) \
	E(X, ACCEPT, setCHANNEL, apple80211_channel_data *, 0x04, 0) \
	E(X, ACCEPT, setAWDL_SYNC_PARAMS, apple80211_awdl_sync_params *, 0x74, 0) \
	E(X, ANSWER, setAWDL_SYNC_ENABLED, apple80211_awdl_sync_enabled *, 0x75, 0x0c) \
	E(X, ACCEPT, setAWDL_EXTENSION_STATE_MACHINE_PARAMETERS, apple80211_awdl_extension_state_machine_parameter *, 0x76, 0) \
	E(X, ACCEPT, setAWDL_ELECTION_ID, apple80211_awdl_election_id *, 0x7a, 0) \
	E(X, ACCEPT, setAWDL_BSSID, apple80211_awdl_bssid *, 0x7d, 0) \
	E(X, ANSWER, setAWDL_ELECTION_METRIC, apple80211_awdl_election_metric *, 0x7e, 0x08) \
	E(X, ANSWER, setAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE, apple80211_awdl_sync_channel_sequence *, 0x81, 0x190) \
	E(X, ANSWER, setAWDL_MASTER_CHANNEL, apple80211_awdl_master_channel *, 0x84, 0x08) \
	E(X, ANSWER, setAWDL_SYNC_STATE, apple80211_awdl_sync_state *, 0x86, 0x18) \
	E(X, ACCEPT, setAWDL_ELECTION_RSSI_THRESHOLDS, apple80211_awdl_election_rssi_thresholds *, 0x87, 0) \
	E(X, ACCEPT, setAWDL_PRESENCE_MODE, apple80211_awdl_presence_mode *, 0x88, 0) \
	E(X, ANSWER, setPEER_CACHE_CONTROL, apple80211_peer_cache_control *, 0x8f, 0x10) \
	E(X, ANSWER, setAWDL_OOB_REQUEST, apple80211_awdl_oob_request *, 0x95, 0x38) \
	E(X, ANSWER, setAWDL_SYNC_FRAME_TEMPLATE, apple80211_awdl_sync_frame_template *, 0x97, 0x10) \
	E(X, ANSWER, setAWDL_ELECTION_PARAMS, apple80211_awdl_election_params *, 0x9b, 0x24) \
	E(X, ACCEPT, setAWDL_PEER_TRAFFIC_REGISTRATION, apple80211_awdl_peer_traffic_registration *, 0xa4, 0) \
	E(X, ACCEPT, setAWDL_SECONDARY_MASTER_CHANNEL, apple80211_awdl_secondary_master_channel *, 0xcd, 0) \
	E(X, ACCEPT, setAWDL_AF_TX_MODE, apple80211_awdl_af_tx_mode *, 0xd0, 0) \
	E(X, ACCEPT, setAWDL_MIN_RATE, apple80211_awdl_min_rate *, 0xd5, 0) \
	E(X, ANSWER, setAWDL_OOB_AUTO_REQUEST, apple80211_awdl_oob_request *, 0xe1, 0x38) \
	E(X, ACCEPT, setAWDL_AWDL_ADVERTISERS, awdl_peer_advert_add *, 0xe5, 0) \
	E(X, ACCEPT, setAWDL_DFSP_UCSA_CONFIG, apple80211_awdl_dfsp_ucsa_config *, 0x107, 0)
// clang-format on

#define RWLN_AWDL_NAMED(X, kind, method, argument, number, size) X(kind, method, argument)
#define RWLN_AWDL_WHOLE(X, kind, method, argument, number, size) X(kind, method, argument, number, size)
#define RWLN_AWDL_REQUESTS(X) RWLN_AWDL_TABLE(RWLN_AWDL_NAMED, X)
#define RWLN_AWDL_NUMBERED(X) RWLN_AWDL_TABLE(RWLN_AWDL_WHOLE, X)
