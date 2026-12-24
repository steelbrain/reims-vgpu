// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2026 thanhnndev and contributors. The notice and licence text are in NOTICE, beside
// this file, which says where this one is from.
//
// IO80211AWDLProtocol, a class of Apple's on macOS 26.7, 15.8 and 14.8 (x86-64): the requests an
// adapter's AWDL interface answers (RequestsAwdl.h), each a pure virtual method of its own.

#pragma once

#include "IO80211VirtualInterface.h"

#if RWLN_AWDL

#include "RequestsAwdl.h"

struct apple80211_awdl_af_sec_payload_request;
struct apple80211_awdl_af_tx_mode;
struct apple80211_awdl_bssid;
struct apple80211_awdl_cap;
struct apple80211_awdl_cca;
struct apple80211_awdl_config_request;
struct apple80211_awdl_dev_stats;
struct apple80211_awdl_device_capabilities;
struct apple80211_awdl_dfsp_config;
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
struct apple80211_awdl_psf_dwell_params;
struct apple80211_awdl_secondary_master_channel;
struct apple80211_awdl_sync_channel_sequence;
struct apple80211_awdl_sync_enabled;
struct apple80211_awdl_sync_frame_template;
struct apple80211_awdl_sync_params;
struct apple80211_awdl_sync_state;
struct apple80211_awdl_txcal_period;
struct apple80211_bssid_data;
struct apple80211_channel_data;
struct apple80211_companion_skywalk_if_create;
struct apple80211_encrypt;
struct apple80211_key;
struct apple80211_llw_params;
struct apple80211_p2p_coex_protection;
struct apple80211_peer_cache_control;
struct apple80211_peer_cache_maximum_size;
struct apple80211_rtg_peer_stats_cfg;
struct apple80211_ssid_data;
struct apple80211_state_data;
struct apple80211_tx_rate;
struct awdl_peer_advert_add;

class IO80211AWDLProtocol : public IO80211VirtualInterface {
	OSDeclareAbstractStructors(IO80211AWDLProtocol)

public:
	// Its own, slots 507 to 569, 502 to 564 on macOS 15 and 487 to 548 on 14.
#define RWLN_PURE(kind, method, argument) virtual IOReturn method(argument data) = 0;
	RWLN_AWDL_REQUESTS(RWLN_PURE)
#undef RWLN_PURE
};

static_assert(sizeof(IO80211AWDLProtocol) == sizeof(IO80211VirtualInterface),
              "IO80211AWDLProtocol has another size");

#endif
