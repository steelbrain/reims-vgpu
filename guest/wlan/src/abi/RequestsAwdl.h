// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2026 thanhnndev and contributors. The notice and licence text are in NOTICE, beside
// this file, which says where this one is from.
//
// The requests macOS makes of an adapter's AWDL interface (IO80211AWDLProtocol.h): 63 on macOS 26.7
// and 15.8, in the order of their slots, 507 to 569 on 26 and 502 to 564 on 15, counted from the
// vtable's first word. macOS 14.8 has all of them but setAWDL_CONFIG, 487 to 548, and macOS 13 has
// them by number, in RequestsAwdl13.h. AWDL is the link between nearby Apple devices that AirDrop
// uses.
//
// RWLN_AWDL_REQUESTS lists them once, as RWLN_REQUESTS (Requests.h) does the station's. What
// ReimsWlanAwdl does with each is its first word: ANSWER, a method of its own; ACCEPT, taken with
// success, where the host's side does it or has no use for it; REFUSE, not supported, which macOS
// carries on from.
//
// Nothing here needs the kernel, so the native tests read it (../../tests/requests_test.cpp).

#pragma once

#include "Release.h"

#if RWLN_SKYWALK
// clang-format off
#if RWLN_MACOS >= 15
#define RWLN_AWDL_CONFIG(X) X(ACCEPT, setAWDL_CONFIG, apple80211_awdl_config_request *)
#else
#define RWLN_AWDL_CONFIG(X)
#endif
#if RWLN_AWDL_TELLS_PEERS
#define RWLN_AWDL_PEERS(X) X(ANSWER, setPEER_CACHE_CONTROL, apple80211_peer_cache_control *)
#else
#define RWLN_AWDL_PEERS(X) X(ACCEPT, setPEER_CACHE_CONTROL, apple80211_peer_cache_control *)
#endif
#define RWLN_AWDL_REQUESTS(X) \
	X(REFUSE, getSSID, apple80211_ssid_data *) /* 507 */ \
	X(REFUSE, getCHANNEL, apple80211_channel_data *) /* 508 */ \
	X(REFUSE, getBSSID, apple80211_bssid_data *) /* 509 */ \
	X(REFUSE, getSTATE, apple80211_state_data *) /* 510 */ \
	X(REFUSE, getAWDL_SYNC_PARAMS, apple80211_awdl_sync_params *) /* 511 */ \
	X(ANSWER, getAWDL_SYNC_ENABLED, apple80211_awdl_sync_enabled *) /* 512 */ \
	X(REFUSE, getAWDL_EXTENSION_STATE_MACHINE_PARAMETERS, apple80211_awdl_extension_state_machine_parameter *) /* 513 */ \
	X(REFUSE, getAWDL_ELECTION_ID, apple80211_awdl_election_id *) /* 514 */ \
	X(REFUSE, getAWDL_ELECTION_METRIC, apple80211_awdl_election_metric *) /* 515 */ \
	X(ANSWER, getAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE, apple80211_awdl_sync_channel_sequence *) /* 516 */ \
	X(REFUSE, getPEER_CACHE_MAXIMUM_SIZE, apple80211_peer_cache_maximum_size *) /* 517 */ \
	X(ANSWER, getAWDL_MASTER_CHANNEL, apple80211_awdl_master_channel *) /* 518 */ \
	X(ANSWER, getAWDL_SYNC_STATE, apple80211_awdl_sync_state *) /* 519 */ \
	X(REFUSE, getAWDL_ELECTION_RSSI_THRESHOLDS, apple80211_awdl_election_rssi_thresholds *) /* 520 */ \
	X(REFUSE, getAWDL_PRESENCE_MODE, apple80211_awdl_presence_mode *) /* 521 */ \
	X(ANSWER, getAWDL_ELECTION_PARAMS, apple80211_awdl_election_params *) /* 522 */ \
	X(REFUSE, getAWDL_DEVICE_CAPABILITIES, apple80211_awdl_device_capabilities *) /* 523 */ \
	X(REFUSE, getAWDL_SECONDARY_MASTER_CHANNEL, apple80211_awdl_secondary_master_channel *) /* 524 */ \
	X(REFUSE, getAWDL_AF_TX_MODE, apple80211_awdl_af_tx_mode *) /* 525 */ \
	X(REFUSE, getAWDL_MIN_RATE, apple80211_awdl_min_rate *) /* 526 */ \
	X(REFUSE, getAWDL_ENCRYPTION_TYPE, apple80211_encrypt *) /* 527 */ \
	X(REFUSE, getAWDL_TXCAL_PERIOD, apple80211_awdl_txcal_period *) /* 528 */ \
	X(REFUSE, getAWDL_DEV_STATS, apple80211_awdl_dev_stats *) /* 529 */ \
	X(REFUSE, getAWDL_DFSP_CONFIG, apple80211_awdl_dfsp_config *) /* 530 */ \
	X(REFUSE, getAWDL_CCA, apple80211_awdl_cca *) /* 531 */ \
	X(REFUSE, getAWDL_AF_SECONDARY_PAYLOAD_CAPABILITIES, apple80211_awdl_cap *) /* 532 */ \
	X(REFUSE, getLLW_PARAMS, apple80211_llw_params *) /* 533 */ \
	X(ACCEPT, setSSID, apple80211_ssid_data *) /* 534 */ \
	X(ACCEPT, setCHANNEL, apple80211_channel_data *) /* 535 */ \
	X(ACCEPT, setAWDL_SYNC_PARAMS, apple80211_awdl_sync_params *) /* 536 */ \
	X(ANSWER, setAWDL_SYNC_ENABLED, apple80211_awdl_sync_enabled *) /* 537 */ \
	X(ACCEPT, setAWDL_EXTENSION_STATE_MACHINE_PARAMETERS, apple80211_awdl_extension_state_machine_parameter *) /* 538 */ \
	X(ACCEPT, setAWDL_ELECTION_ID, apple80211_awdl_election_id *) /* 539 */ \
	X(ACCEPT, setAWDL_BSSID, apple80211_awdl_bssid *) /* 540 */ \
	X(ANSWER, setAWDL_ELECTION_METRIC, apple80211_awdl_election_metric *) /* 541 */ \
	X(ANSWER, setAWDL_SYNCHRONIZATION_CHANNEL_SEQUENCE, apple80211_awdl_sync_channel_sequence *) /* 542 */ \
	X(ANSWER, setAWDL_MASTER_CHANNEL, apple80211_awdl_master_channel *) /* 543 */ \
	X(ANSWER, setAWDL_SYNC_STATE, apple80211_awdl_sync_state *) /* 544 */ \
	X(ACCEPT, setAWDL_ELECTION_RSSI_THRESHOLDS, apple80211_awdl_election_rssi_thresholds *) /* 545 */ \
	X(ACCEPT, setAWDL_PRESENCE_MODE, apple80211_awdl_presence_mode *) /* 546 */ \
	RWLN_AWDL_PEERS(X) /* 547 */ \
	X(ANSWER, setAWDL_OOB_REQUEST, apple80211_awdl_oob_request *) /* 548 */ \
	X(ANSWER, setAWDL_SYNC_FRAME_TEMPLATE, apple80211_awdl_sync_frame_template *) /* 549 */ \
	X(ANSWER, setAWDL_ELECTION_PARAMS, apple80211_awdl_election_params *) /* 550 */ \
	X(ACCEPT, setAWDL_PEER_TRAFFIC_REGISTRATION, apple80211_awdl_peer_traffic_registration *) /* 551 */ \
	X(ACCEPT, setAWDL_SECONDARY_MASTER_CHANNEL, apple80211_awdl_secondary_master_channel *) /* 552 */ \
	X(ACCEPT, setAWDL_AF_TX_MODE, apple80211_awdl_af_tx_mode *) /* 553 */ \
	X(ACCEPT, setAWDL_MIN_RATE, apple80211_awdl_min_rate *) /* 554 */ \
	X(ACCEPT, setAWDL_ENCRYPTION_KEYS, apple80211_key *) /* 555 */ \
	X(ACCEPT, setAWDL_ENCRYPTION_TYPE, apple80211_encrypt *) /* 556 */ \
	X(ANSWER, setAWDL_OOB_AUTO_REQUEST, apple80211_awdl_oob_request *) /* 557 */ \
	X(ACCEPT, setAWDL_TXCAL_PERIOD, apple80211_awdl_txcal_period *) /* 558 */ \
	X(ACCEPT, setAWDL_AWDL_ADVERTISERS, awdl_peer_advert_add *) /* 559 */ \
	X(ACCEPT, setAWDL_DFSP_CONFIG, apple80211_awdl_dfsp_config *) /* 560 */ \
	X(ACCEPT, setAWDL_DFSP_UCSA_CONFIG, apple80211_awdl_dfsp_ucsa_config *) /* 561 */ \
	X(REFUSE, setCOMPANION_SKYWALK_IF_CREATE, apple80211_companion_skywalk_if_create *) /* 562 */ \
	X(REFUSE, setAWDL_OOB_SEC_PAYLOAD_REQUEST, apple80211_awdl_af_sec_payload_request *) /* 563 */ \
	X(REFUSE, setLLW_PARAMS, apple80211_llw_params *) /* 564 */ \
	X(ACCEPT, setTX_RATE, apple80211_tx_rate *) /* 565 */ \
	X(ACCEPT, setP2P_COEX_PROTECTION, apple80211_p2p_coex_protection *) /* 566 */ \
	X(ACCEPT, setPSF_DWELL, apple80211_awdl_psf_dwell_params *) /* 567 */ \
	RWLN_AWDL_CONFIG(X) /* 568 */ \
	X(ACCEPT, setAWDL_RTG_PEER_STATS_CONFIG, apple80211_rtg_peer_stats_cfg *) /* 569 */
// clang-format on
#else
#include "RequestsAwdl13.h"
#endif

#define RWLN_COUNT_AWDL_REQUEST(kind, method, argument) +1
static constexpr unsigned kRwlnAwdlRequests = 0 RWLN_AWDL_REQUESTS(RWLN_COUNT_AWDL_REQUEST);
#undef RWLN_COUNT_AWDL_REQUEST
