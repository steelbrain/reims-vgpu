// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IO80211InfraProtocol, a class of Apple's on macOS 26.7 (x86-64): the 199 requests an adapter's
// interface answers, each a pure virtual method of its own, in their slots' order from 471 on.
//
// RWLN_REQUESTS lists them once. What ReimsWlanInterface does with each is its first word:
// ANSWER, a method of its own; ACCEPT, taken with success, where macOS configures what the host's
// radio does by itself; REFUSE, not supported, which macOS carries on from.

#pragma once

#include "IO80211InfraInterface.h"

struct appl80211_chip_diags_data;
struct appl80211_sleep_on_inactivity_config;
struct apple80211AssocCandidates;
struct apple80211ChannelInfo;
struct apple80211ScanRequest;
struct apple80211_apmode_data;
struct apple80211_associated_sleep_config;
struct apple80211_battery_ps_config;
struct apple80211_bcn_mute_config;
struct apple80211_beacon_info_t;
struct apple80211_beacon_msg;
struct apple80211_bg_motion_profile;
struct apple80211_bg_network;
struct apple80211_bg_params;
struct apple80211_bg_scan;
struct apple80211_bgscan_cached_network_data_list;
struct apple80211_btcoex_2g_chain_disable;
struct apple80211_btcoex_ext_profile;
struct apple80211_btcoex_max_nss_for_ap_data;
struct apple80211_btcoex_profile;
struct apple80211_btcoex_profile_active_data;
struct apple80211_bypass_tx_power_cap;
struct apple80211_channel_data;
struct apple80211_channels_info;
struct apple80211_chip_power_limit;
struct apple80211_chip_stats;
struct apple80211_congestion_control_indication;
struct apple80211_country_channel_data;
struct apple80211_crash_command;
struct apple80211_dbg_guard_time_params;
struct apple80211_device_accessory_info;
struct apple80211_device_orientation;
struct apple80211_dhcp_renewal_data;
struct apple80211_drbg_entropy;
struct apple80211_dual_power_mode_params;
struct apple80211_dynamic_rssi_window_config;
struct apple80211_dynsar_detail;
struct apple80211_eap_filter_config;
struct apple80211_extended_bss_info;
struct apple80211_facetime_wificalling_params;
struct apple80211_fastlane;
struct apple80211_feature_flags;
struct apple80211_fw_clock_info;
struct apple80211_fw_clock_source;
struct apple80211_fw_hot_channels;
struct apple80211_gas_query_t;
struct apple80211_guard_interval_data;
struct apple80211_he_capability;
struct apple80211_he_counters_ctl;
struct apple80211_host_clock_info;
struct apple80211_hp2p_ctrl;
struct apple80211_ht_capability;
struct apple80211_hw_mac_address;
struct apple80211_ie_data;
struct apple80211_infra_enumerated;
struct apple80211_interface_setting;
struct apple80211_ipv4_params;
struct apple80211_ipv6_params;
struct apple80211_key;
struct apple80211_le_scan_params;
struct apple80211_leaky_ap_setting;
struct apple80211_leave_network;
struct apple80211_legacy_roam_profile_config;
struct apple80211_limited_aggregation_config;
struct apple80211_lmtpc_config;
struct apple80211_low_latency_info;
struct apple80211_lqm_config_t;
struct apple80211_lqm_statistics;
struct apple80211_lqm_summary;
struct apple80211_mcs_data;
struct apple80211_mcs_vht_data;
struct apple80211_mimo_config;
struct apple80211_mimo_status;
struct apple80211_mitigate_interference;
struct apple80211_mws_accessory_power_limit;
struct apple80211_mws_antenna_selection;
struct apple80211_mws_condition_id_config;
struct apple80211_mws_rfem_config;
struct apple80211_mws_scan_freq;
struct apple80211_mws_scan_freq_mode;
struct apple80211_mws_time_sharing;
struct apple80211_mws_wifi_channel_bitmap;
struct apple80211_ndd_data;
struct apple80211_network_data;
struct apple80211_noise_per_ant_t;
struct apple80211_nss_data;
struct apple80211_offload_arp_data;
struct apple80211_offload_ndp_data;
struct apple80211_offload_tcpka_enable_t;
struct apple80211_opmode_data;
struct apple80211_os_eligibility;
struct apple80211_p2p_device_capability;
struct apple80211_pm_mode;
struct apple80211_pmk;
struct apple80211_power_budget_t;
struct apple80211_power_debug_info;
struct apple80211_power_profile;
struct apple80211_powersave_data;
struct apple80211_powertable_version_data;
struct apple80211_private_mac_data;
struct apple80211_ranging_authenticate_request_t;
struct apple80211_ranging_capabilities_t;
struct apple80211_ranging_enable_request_t;
struct apple80211_ranging_start_request_t;
struct apple80211_rate_data;
struct apple80211_reassoc;
struct apple80211_reset_command;
struct apple80211_roam_cache_data;
struct apple80211_roam_profile_all_bands;
struct apple80211_roam_profile_config;
struct apple80211_rsdb_capability;
struct apple80211_rsn_xe_data;
struct apple80211_rssi_data;
struct apple80211_sdb_enable;
struct apple80211_sensing_data_t;
struct apple80211_sensing_disable_t;
struct apple80211_sensing_enable_t;
struct apple80211_set_property_unserialized_data;
struct apple80211_set_roam_lock;
struct apple80211_sib_coex_status;
struct apple80211_slow_wifi_feature_enabled;
struct apple80211_smartcca_opmode;
struct apple80211_standalone_state;
struct apple80211_state_data;
struct apple80211_sup_channel_data;
struct apple80211_system_sleep_config;
struct apple80211_thermal_index_t;
struct apple80211_timestamping_en;
struct apple80211_timesync_gpio;
struct apple80211_timesync_info;
struct apple80211_timesync_rx_policy;
struct apple80211_timesync_stats;
struct apple80211_timesync_tx_policy;
struct apple80211_tko_dump;
struct apple80211_tko_params;
struct apple80211_traffic_eng_params;
struct apple80211_trap_info_data;
struct apple80211_trap_mini_dump_data;
struct apple80211_tx_mode_config;
struct apple80211_txpower_data;
struct apple80211_txrx_chain_info;
struct apple80211_usb_host_notification_data;
struct apple80211_user_roam_cache;
struct apple80211_vht_capability;
struct apple80211_virt_if_create_data;
struct apple80211_voice_ind_state;
struct apple80211_wcl_abort_join;
struct apple80211_wcl_action_frame;
struct apple80211_wcl_arp_mode;
struct apple80211_wcl_low_latency_stats;
struct apple80211_wcl_qos_params;
struct apple80211_wcl_real_time_mode;
struct apple80211_wcl_traffic_counters;
struct apple80211_wcl_ulofdma_state;
struct apple80211_wcl_wnm_config_t;
struct apple80211_wcl_wnm_offload_t;
struct apple80211_wifi_assertion_data;
struct apple80211_wow_low_power_mode;
struct apple80211_wow_test_data;
struct bss_blacklist;
struct scanHomeAndAwayTime;
struct triggerCC;

// clang-format off
#define RWLN_REQUESTS(X) \
	X(ANSWER, getCHANNEL, apple80211_channel_data *) /* 471 */ \
	X(ANSWER, getPOWERSAVE, apple80211_powersave_data *) /* 472 */ \
	X(REFUSE, getTXPOWER, apple80211_txpower_data *) /* 473 */ \
	X(ANSWER, getRATE, apple80211_rate_data *) /* 474 */ \
	X(ANSWER, getOP_MODE, apple80211_opmode_data *) /* 475 */ \
	X(ANSWER, getRSSI, apple80211_rssi_data *) /* 476 */ \
	X(ANSWER, getSUPPORTED_CHANNELS, apple80211_sup_channel_data *) /* 477 */ \
	X(ANSWER, getGUARD_INTERVAL, apple80211_guard_interval_data *) /* 478 */ \
	X(ANSWER, getMCS, apple80211_mcs_data *) /* 479 */ \
	X(REFUSE, getPOWER_DEBUG_INFO, apple80211_power_debug_info *) /* 480 */ \
	X(REFUSE, getHT_CAPABILITY, apple80211_ht_capability *) /* 481 */ \
	X(ANSWER, getMCS_VHT, apple80211_mcs_vht_data *) /* 482 */ \
	X(REFUSE, getCHANNELS_INFO, apple80211_channels_info *) /* 483 */ \
	X(REFUSE, getVHT_CAPABILITY, apple80211_vht_capability *) /* 484 */ \
	X(REFUSE, getROAM_PROFILE, apple80211_roam_profile_all_bands *) /* 485 */ \
	X(REFUSE, getCHIP_COUNTER_STATS, apple80211_chip_stats *) /* 486 */ \
	X(REFUSE, getDBG_GUARD_TIME_PARAMS, apple80211_dbg_guard_time_params *) /* 487 */ \
	X(REFUSE, getLEAKY_AP_STATS_MODE, apple80211_leaky_ap_setting *) /* 488 */ \
	X(REFUSE, getCOUNTRY_CHANNELS, apple80211_country_channel_data *) /* 489 */ \
	X(REFUSE, getPRIVATE_MAC, apple80211_private_mac_data *) /* 490 */ \
	X(REFUSE, getRANGING_ENABLE, apple80211_ranging_enable_request_t *) /* 491 */ \
	X(REFUSE, getRANGING_START, apple80211_ranging_start_request_t *) /* 492 */ \
	X(REFUSE, getAWDL_RSDB_CAPS, apple80211_rsdb_capability *) /* 493 */ \
	X(REFUSE, getTKO_PARAMS, apple80211_tko_params *) /* 494 */ \
	X(REFUSE, getTKO_DUMP, apple80211_tko_dump *) /* 495 */ \
	X(ANSWER, getHW_SUPPORTED_CHANNELS, apple80211_sup_channel_data *) /* 496 */ \
	X(REFUSE, getBTCOEX_PROFILE, apple80211_btcoex_profile *) /* 497 */ \
	X(REFUSE, getBTCOEX_PROFILE_ACTIVE, apple80211_btcoex_profile_active_data *) /* 498 */ \
	X(REFUSE, getTRAP_INFO, apple80211_trap_info_data *) /* 499 */ \
	X(REFUSE, getTHERMAL_INDEX, apple80211_thermal_index_t *) /* 500 */ \
	X(REFUSE, getMAX_NSS_FOR_AP, apple80211_btcoex_max_nss_for_ap_data *) /* 501 */ \
	X(REFUSE, getBTCOEX_2G_CHAIN_DISABLE, apple80211_btcoex_2g_chain_disable *) /* 502 */ \
	X(REFUSE, getPOWER_BUDGET, apple80211_power_budget_t *) /* 503 */ \
	X(REFUSE, getOFFLOAD_TCPKA_ENABLE, apple80211_offload_tcpka_enable_t *) /* 504 */ \
	X(REFUSE, getRANGING_CAPS, apple80211_ranging_capabilities_t *) /* 505 */ \
	X(REFUSE, getLQM_CONFIG, apple80211_lqm_config_t *) /* 506 */ \
	X(REFUSE, getTRAP_CRASHTRACER_MINI_DUMP, apple80211_trap_mini_dump_data *) /* 507 */ \
	X(REFUSE, getBEACON_INFO, apple80211_beacon_info_t *) /* 508 */ \
	X(REFUSE, getCHIP_POWER_RANGE, apple80211_chip_power_limit *) /* 509 */ \
	X(REFUSE, getNSS, apple80211_nss_data *) /* 510 */ \
	X(ANSWER, getHW_ADDR, apple80211_hw_mac_address *) /* 511 */ \
	X(REFUSE, getCHIP_DIAGS, appl80211_chip_diags_data *) /* 512 */ \
	X(REFUSE, getHP2P_CTRL, apple80211_hp2p_ctrl *) /* 513 */ \
	X(REFUSE, getBSS_BLACKLIST, bss_blacklist *) /* 514 */ \
	X(REFUSE, getTXRX_CHAIN_INFO, apple80211_txrx_chain_info *) /* 515 */ \
	X(REFUSE, getMIMO_STATUS, apple80211_mimo_status *) /* 516 */ \
	X(REFUSE, getCUR_PMK, apple80211_pmk *) /* 517 */ \
	X(REFUSE, getDYNSAR_DETAIL, apple80211_dynsar_detail *) /* 518 */ \
	X(REFUSE, getCOUNTRY_CHANNELS_INFO, apple80211_channels_info *) /* 519 */ \
	X(REFUSE, getLQM_SUMMARY, apple80211_lqm_summary *) /* 520 */ \
	X(REFUSE, getSLOW_WIFI_FEATURE_ENABLED, apple80211_slow_wifi_feature_enabled *) /* 521 */ \
	X(REFUSE, getTIMESYNC_INFO, apple80211_timesync_info *) /* 522 */ \
	X(REFUSE, getSENSING_DATA, apple80211_sensing_data_t *) /* 523 */ \
	X(REFUSE, getWCL_FW_HOT_CHANNELS, apple80211_fw_hot_channels *) /* 524 */ \
	X(ANSWER, getWCL_LOW_LATENCY_INFO, apple80211_low_latency_info *) /* 525 */ \
	X(ANSWER, getWCL_BSS_INFO, apple80211_beacon_msg *) /* 526 */ \
	X(ANSWER, getWCL_TRAFFIC_COUNTERS, apple80211_wcl_traffic_counters *) /* 527 */ \
	X(REFUSE, getWCL_GET_TX_BLANKING_STATUS, uint32_t *) /* 528 */ \
	X(REFUSE, getHE_COUNTERS, apple80211_he_counters_ctl *) /* 529 */ \
	X(REFUSE, getWCL_CHANNELS_INFO, apple80211ChannelInfo *) /* 530 */ \
	X(REFUSE, getRSN_XE, apple80211_rsn_xe_data *) /* 531 */ \
	X(REFUSE, getSIB_COEX_STATUS, apple80211_sib_coex_status *) /* 532 */ \
	X(ANSWER, getWCL_EXTENDED_BSS_INFO, apple80211_extended_bss_info *) /* 533 */ \
	X(REFUSE, getWCL_LOW_LATENCY_INFO_STATS, apple80211_wcl_low_latency_stats *) /* 534 */ \
	X(REFUSE, getWCL_BGSCAN_CACHE_RESULT, apple80211_bgscan_cached_network_data_list *) /* 535 */ \
	X(REFUSE, getWCL_WNM_OFFLOAD, apple80211_wcl_wnm_offload_t *) /* 536 */ \
	X(REFUSE, getWIFI_NOISE_PER_ANT, apple80211_noise_per_ant_t *) /* 537 */ \
	X(REFUSE, getFW_CLOCK_INFO, apple80211_fw_clock_info *) /* 538 */ \
	X(REFUSE, getTIMESYNC_STATS, apple80211_timesync_stats *) /* 539 */ \
	X(REFUSE, getSYSTEM_SLEEP_CONFIG, apple80211_system_sleep_config *) /* 540 */ \
	X(REFUSE, getSMARTCCA_OPMODE, apple80211_smartcca_opmode *) /* 541 */ \
	X(REFUSE, getLQM_STATISTICS, apple80211_lqm_statistics *) /* 542 */ \
	X(REFUSE, getHE_CAPABILITY, apple80211_he_capability *) /* 543 */ \
	X(REFUSE, getDEVICE_ORIENTATION, apple80211_device_orientation *) /* 544 */ \
	X(REFUSE, getACCESSORY_STATE, apple80211_device_accessory_info *) /* 545 */ \
	X(REFUSE, getP2P_DEVICE_CAPABILITY, apple80211_p2p_device_capability *) /* 546 */ \
	X(REFUSE, getPOWERTABLE_VERSION, apple80211_powertable_version_data *) /* 547 */ \
	X(REFUSE, setCIPHER_KEY, apple80211_key *) /* 548 */ \
	X(REFUSE, setCHANNEL, apple80211_channel_data *) /* 549 */ \
	X(REFUSE, setPOWERSAVE, apple80211_powersave_data *) /* 550 */ \
	X(REFUSE, setTXPOWER, apple80211_txpower_data *) /* 551 */ \
	X(REFUSE, setRATE, apple80211_rate_data *) /* 552 */ \
	X(REFUSE, setIBSS_MODE, apple80211_network_data *) /* 553 */ \
	X(REFUSE, setAP_MODE, apple80211_apmode_data *) /* 554 */ \
	X(REFUSE, setIE, apple80211_ie_data *) /* 555 */ \
	X(REFUSE, setWOW_TEST, apple80211_wow_test_data *) /* 556 */ \
	X(REFUSE, setCLEAR_PMKSA_CACHE, void *) /* 557 */ \
	X(REFUSE, setVIRTUAL_IF_CREATE, apple80211_virt_if_create_data *) /* 558 */ \
	X(REFUSE, setHT_CAPABILITY, apple80211_ht_capability *) /* 559 */ \
	X(REFUSE, setOFFLOAD_ARP, apple80211_offload_arp_data *) /* 560 */ \
	X(REFUSE, setOFFLOAD_NDP, apple80211_offload_ndp_data *) /* 561 */ \
	X(REFUSE, setGAS_REQ, apple80211_gas_query_t *) /* 562 */ \
	X(REFUSE, setVHT_CAPABILITY, apple80211_vht_capability *) /* 563 */ \
	X(REFUSE, setROAM_PROFILE, apple80211_roam_profile_all_bands *) /* 564 */ \
	X(REFUSE, setDBG_GUARD_TIME_PARAMS, apple80211_dbg_guard_time_params *) /* 565 */ \
	X(REFUSE, setLEAKY_AP_STATS_MODE, apple80211_leaky_ap_setting *) /* 566 */ \
	X(REFUSE, setPRIVATE_MAC, apple80211_private_mac_data *) /* 567 */ \
	X(REFUSE, setRESET_CHIP, apple80211_reset_command *) /* 568 */ \
	X(REFUSE, setCRASH, apple80211_crash_command *) /* 569 */ \
	X(REFUSE, setRANGING_ENABLE, apple80211_ranging_enable_request_t *) /* 570 */ \
	X(REFUSE, setRANGING_START, apple80211_ranging_start_request_t *) /* 571 */ \
	X(REFUSE, setRANGING_AUTHENTICATE, apple80211_ranging_authenticate_request_t *) /* 572 */ \
	X(REFUSE, setTKO_PARAMS, apple80211_tko_params *) /* 573 */ \
	X(REFUSE, setBTCOEX_PROFILE, apple80211_btcoex_profile *) /* 574 */ \
	X(REFUSE, setBTCOEX_PROFILE_ACTIVE, apple80211_btcoex_profile_active_data *) /* 575 */ \
	X(REFUSE, setTHERMAL_INDEX, apple80211_thermal_index_t *) /* 576 */ \
	X(REFUSE, setBTCOEX_2G_CHAIN_DISABLE, apple80211_btcoex_2g_chain_disable *) /* 577 */ \
	X(REFUSE, setPOWER_BUDGET, apple80211_power_budget_t *) /* 578 */ \
	X(REFUSE, setOFFLOAD_TCPKA_ENABLE, apple80211_offload_tcpka_enable_t *) /* 579 */ \
	X(REFUSE, setLQM_CONFIG, apple80211_lqm_config_t *) /* 580 */ \
	X(REFUSE, setDYNAMIC_RSSI_WINDOW_CONFIG, apple80211_dynamic_rssi_window_config *) /* 581 */ \
	X(ACCEPT, setUSB_HOST_NOTIFICATION, apple80211_usb_host_notification_data *) /* 582 */ \
	X(REFUSE, setHP2P_CTRL, apple80211_hp2p_ctrl *) /* 583 */ \
	X(REFUSE, setBSS_BLACKLIST, bss_blacklist *) /* 584 */ \
	X(REFUSE, setSET_PROPERTY, apple80211_set_property_unserialized_data *) /* 585 */ \
	X(REFUSE, setROAM_CACHE_UPDATE, apple80211_roam_cache_data *) /* 586 */ \
	X(REFUSE, setPM_MODE, apple80211_pm_mode *) /* 587 */ \
	X(REFUSE, setSET_WIFI_ASSERTION_STATE, apple80211_wifi_assertion_data *) /* 588 */ \
	X(REFUSE, setREALTIME_QOS_MSCS, apple80211_state_data *) /* 589 */ \
	X(REFUSE, setSENSING_ENABLE, apple80211_sensing_enable_t *) /* 590 */ \
	X(REFUSE, setSENSING_DISABLE, apple80211_sensing_disable_t *) /* 591 */ \
	X(ANSWER, setWCL_LEAVE_NETWORK, apple80211_leave_network *) /* 592 */ \
	X(REFUSE, setWCL_REASSOC, apple80211_reassoc *) /* 593 */ \
	X(ACCEPT, setWCL_SET_ROAM_LOCK, apple80211_set_roam_lock *) /* 594 */ \
	X(REFUSE, setWCL_LEGACY_ROAM_PROFILE_CONFIG, apple80211_legacy_roam_profile_config *) /* 595 */ \
	X(REFUSE, setWCL_ROAM_PROFILE_CONFIG, apple80211_roam_profile_config *) /* 596 */ \
	X(REFUSE, setWCL_ROAM_USER_CACHE, apple80211_user_roam_cache *) /* 597 */ \
	X(ANSWER, setWCL_SCAN_ABORT, void *) /* 598 */ \
	X(REFUSE, setWCL_REAL_TIME_MODE, apple80211_wcl_real_time_mode *) /* 599 */ \
	X(ACCEPT, setWCL_ARP_MODE, apple80211_wcl_arp_mode *) /* 600 */ \
	X(ANSWER, setWCL_JOIN_ABORT, apple80211_wcl_abort_join *) /* 601 */ \
	X(ACCEPT, setWCL_TRIGGER_CC, triggerCC *) /* 602 */ \
	X(ANSWER, setWCL_SCAN_REQ, apple80211ScanRequest *) /* 603 */ \
	X(ANSWER, setWCL_ASSOCIATE, apple80211AssocCandidates *) /* 604 */ \
	X(ACCEPT, setWCL_QOS_PARAMS, apple80211_wcl_qos_params *) /* 605 */ \
	X(ACCEPT, setWCL_LINK_UP_DONE, void *) /* 606 */ \
	X(ACCEPT, setWCL_SET_SCAN_HOME_AWAY_TIME, scanHomeAndAwayTime *) /* 607 */ \
	X(REFUSE, setVOICE_IND_STATE, apple80211_voice_ind_state *) /* 608 */ \
	X(REFUSE, setRSN_XE, apple80211_rsn_xe_data *) /* 609 */ \
	X(REFUSE, setMWS_ACCESSORY_POWER_LIMIT_WIFI_ENH, apple80211_mws_accessory_power_limit *) /* 610 */ \
	X(REFUSE, setWCL_ULOFDMA_STATE, apple80211_wcl_ulofdma_state *) /* 611 */ \
	X(REFUSE, setWCL_ACTION_FRAME, apple80211_wcl_action_frame *) /* 612 */ \
	X(REFUSE, setGAS_ABORT, void *) /* 613 */ \
	X(ACCEPT, setOS_FEATURE_FLAGS, apple80211_feature_flags *) /* 614 */ \
	X(REFUSE, setDHCP_RENEWAL_DATA, apple80211_dhcp_renewal_data *) /* 615 */ \
	X(REFUSE, setBATTERY_POWERSAVE_CONFIG, apple80211_battery_ps_config *) /* 616 */ \
	X(REFUSE, setMIMO_CONFIG, apple80211_mimo_config *) /* 617 */ \
	X(REFUSE, setWCL_CONFIG_BG_MOTIONPROFILE, apple80211_bg_motion_profile *) /* 618 */ \
	X(REFUSE, setWCL_CONFIG_BG_NETWORK, apple80211_bg_network *) /* 619 */ \
	X(REFUSE, setWCL_CONFIG_BGSCAN, apple80211_bg_scan *) /* 620 */ \
	X(REFUSE, setWCL_CONFIG_BG_PARAMS, apple80211_bg_params *) /* 621 */ \
	X(REFUSE, setPOWER_PROFILE, apple80211_power_profile *) /* 622 */ \
	X(REFUSE, setHEARTBEAT, void *) /* 623 */ \
	X(REFUSE, setINTERFACE_SETTING, apple80211_interface_setting *) /* 624 */ \
	X(REFUSE, setBYPASS_TX_POWER_CAP, apple80211_bypass_tx_power_cap *) /* 625 */ \
	X(REFUSE, setFACETIME_WIFICALLING_PARAMS, apple80211_facetime_wificalling_params *) /* 626 */ \
	X(REFUSE, setIPV4_PARAMS, apple80211_ipv4_params *) /* 627 */ \
	X(ACCEPT, setWCL_WNM_OPS, apple80211_wcl_wnm_config_t *) /* 628 */ \
	X(REFUSE, setWCL_WNM_OFFLOAD, apple80211_wcl_wnm_offload_t *) /* 629 */ \
	X(REFUSE, setWCL_LIMITED_AGGREGATION, apple80211_limited_aggregation_config *) /* 630 */ \
	X(REFUSE, setWCL_BCN_MUTE_CONFIG, apple80211_bcn_mute_config *) /* 631 */ \
	X(REFUSE, setEAP_FILTER_CONFIG, apple80211_eap_filter_config *) /* 632 */ \
	X(REFUSE, setWOW_LOW_POWER_MODE, apple80211_wow_low_power_mode *) /* 633 */ \
	X(REFUSE, setDUAL_POWER_MODE, apple80211_dual_power_mode_params *) /* 634 */ \
	X(ACCEPT, setWCL_UPDATE_FAST_LANE, apple80211_fastlane *) /* 635 */ \
	X(REFUSE, setWCL_ASSOCIATED_SLEEP, apple80211_associated_sleep_config *) /* 636 */ \
	X(REFUSE, setCONGESTION_CTRL_IND, apple80211_congestion_control_indication *) /* 637 */ \
	X(REFUSE, setSTAND_ALONE_MODE_STATE, apple80211_standalone_state *) /* 638 */ \
	X(REFUSE, setIPV6_PARAMS, apple80211_ipv6_params *) /* 639 */ \
	X(ACCEPT, setINFRA_ENUMERATED, apple80211_infra_enumerated *) /* 640 */ \
	X(REFUSE, setLMTPC_CONFIG, apple80211_lmtpc_config *) /* 641 */ \
	X(REFUSE, setTRAFFIC_ENG_PARAMS, apple80211_traffic_eng_params *) /* 642 */ \
	X(REFUSE, setLE_SCAN_PARAM, apple80211_le_scan_params *) /* 643 */ \
	X(REFUSE, setTIMESYNC_GPIO, apple80211_timesync_gpio *) /* 644 */ \
	X(REFUSE, setHOST_CLOCK_INFO, apple80211_host_clock_info *) /* 645 */ \
	X(REFUSE, setFW_CLOCK_SOURCE, apple80211_fw_clock_source *) /* 646 */ \
	X(REFUSE, setTIMESYNC_TX_POLICY, apple80211_timesync_tx_policy *) /* 647 */ \
	X(REFUSE, setTIMESYNC_RX_POLICY, apple80211_timesync_rx_policy *) /* 648 */ \
	X(REFUSE, setTIMESTAMPING_EN, apple80211_timestamping_en *) /* 649 */ \
	X(REFUSE, setWCL_SOI_CONFIG, appl80211_sleep_on_inactivity_config *) /* 650 */ \
	X(REFUSE, setMWS_TIME_SHARING_WIFI_ENH, apple80211_mws_time_sharing *) /* 651 */ \
	X(REFUSE, setMWS_WIFI_TYPE_7_BITMAP_WIFI_ENH, apple80211_mws_wifi_channel_bitmap *) /* 652 */ \
	X(REFUSE, setMWS_COEX_BITMAP_WIFI_ENH, apple80211_mws_wifi_channel_bitmap *) /* 653 */ \
	X(REFUSE, setMWS_DISABLE_OCL_BITMAP_WIFI_ENH, apple80211_mws_wifi_channel_bitmap *) /* 654 */ \
	X(REFUSE, setMWS_RFEM_CONFIG_WIFI_ENH, apple80211_mws_rfem_config *) /* 655 */ \
	X(REFUSE, setMWS_ASSOC_PROTECTION_BITMAP_WIFI_ENH, apple80211_mws_wifi_channel_bitmap *) /* 656 */ \
	X(REFUSE, setMWS_SCAN_FREQ_WIFI_ENH, apple80211_mws_scan_freq *) /* 657 */ \
	X(REFUSE, setMWS_SCAN_FREQ_MODE_WIFI_ENH, apple80211_mws_scan_freq_mode *) /* 658 */ \
	X(REFUSE, setMWS_CONDITION_ID_BITMAP_WIFI_ENH, apple80211_mws_condition_id_config *) /* 659 */ \
	X(REFUSE, setMWS_ANTENNA_SELECTION_WIFI_ENH, apple80211_mws_antenna_selection *) /* 660 */ \
	X(REFUSE, setNDD_REQ, apple80211_ndd_data *) /* 661 */ \
	X(ACCEPT, setDBRG_ENTROPY, apple80211_drbg_entropy *) /* 662 */ \
	X(REFUSE, setSDB_ENABLE, apple80211_sdb_enable *) /* 663 */ \
	X(REFUSE, setBTCOEX_EXT_PROFILE, apple80211_btcoex_ext_profile *) /* 664 */ \
	X(REFUSE, setDEVICE_ORIENTATION, apple80211_device_orientation *) /* 665 */ \
	X(REFUSE, setACCESSORY_STATE, apple80211_device_accessory_info *) /* 666 */ \
	X(REFUSE, setOS_ELIGIBILITY, apple80211_os_eligibility *) /* 667 */ \
	X(REFUSE, setTX_MODE_CONFIG, apple80211_tx_mode_config *) /* 668 */ \
	X(REFUSE, setMITIGATE_INTERFERENCE, apple80211_mitigate_interference *) /* 669 */
// clang-format on

// How many there are.
#define RWLN_COUNT(kind, method, argument) +1
static constexpr uint32_t kRwlnRequests = 0 RWLN_REQUESTS(RWLN_COUNT);
#undef RWLN_COUNT

class IO80211InfraProtocol : public IO80211InfraInterface {
	OSDeclareAbstractStructors(IO80211InfraProtocol)

public:
#define RWLN_PURE(kind, method, argument) virtual IOReturn method(argument a1) = 0;
	RWLN_REQUESTS(RWLN_PURE)
#undef RWLN_PURE
};

static_assert(sizeof(IO80211InfraProtocol) == 0x130, "IO80211InfraProtocol has another size");
