// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// The requests an adapter's interface answers on macOS 14.8 (IO80211InfraProtocol.h): 231, in the
// order of their slots, which the numbers are, from 453 on. They are another list than 15's and
// 26's (Requests.h, which includes this one): macOS 14 asks the driver itself to scan, to hand over
// what it heard, to join and to leave, and asks it what it is connected to. The order is
// macOS 14.8.9's.
//
// What the first word says is told in Requests.h. The requests of the later way to scan and join
// (WCL) are there too, and nothing in this release's family asks them.

#pragma once

struct apple80211_abort_scan;
struct apple80211_ap_ie_data;
struct apple80211_assoc_candidates;
struct apple80211_assoc_data;
struct apple80211_assoc_ready;
struct apple80211_assoc_status_data;
struct apple80211_authtype_data;
struct apple80211_awdl_forced_roam_config;
struct apple80211_beacon_period_data;
struct apple80211_bgscan_data;
struct apple80211_blocked_bands;
struct apple80211_bssid_data;
struct apple80211_capture_debug_info_t;
struct apple80211_colocated_network_scope_id;
struct apple80211_country_band_support;
struct apple80211_deauth_data;
struct apple80211_disassoc_data;
struct apple80211_dtim_int_data;
struct apple80211_extended_stats;
struct apple80211_gas_peer_t;
struct apple80211_gas_result_t;
struct apple80211_he_mcs_index_set_data;
struct apple80211_host_ap_mode_hidden_t;
struct apple80211_interface_cca_data;
struct apple80211_link_changed_event_data;
struct apple80211_linkdown_debounce_status;
struct apple80211_locale_data;
struct apple80211_mac_randomisation_status;
struct apple80211_mcs_index_set_data;
struct apple80211_nan_link_association_info;
struct apple80211_network_flags;
struct apple80211_noise_data;
struct apple80211_offload_scan_data;
struct apple80211_p2p_steering_metrics;
struct apple80211_phymode_data;
struct apple80211_rate_set_data;
struct apple80211_roam_profile_band_data;
struct apple80211_roam_profile_configV1;
struct apple80211_rsn_conf_data;
struct apple80211_rsn_ie_data;
struct apple80211_rssi_bounds_data;
struct apple80211_scan_control_params;
struct apple80211_scan_data;
struct apple80211_scan_result;
struct apple80211_set_mac_address;
struct apple80211_set_multi_ap_env;
struct apple80211_softap_csa_params;
struct apple80211_softap_extended_capabilities_info;
struct apple80211_softap_params;
struct apple80211_softap_stats;
struct apple80211_softap_wifi_network_info;
struct apple80211_ssid_data;
struct apple80211_ssid_transition_feature_enabled;
struct apple80211_sta_authorize_data;
struct apple80211_sta_data;
struct apple80211_sta_disassoc_data;
struct apple80211_sta_ie_data;
struct apple80211_sta_roam_data;
struct apple80211_sta_stats_data;
struct apple80211_stats_data;
struct apple80211_suppress_scans_t;
struct apple80211_vht_mcs_index_set_data;
struct apple80211_wcl_garp_mode;
struct apple80211_wcl_protect_ip_mode;
struct apple80211_wcl_real_time_policy;
struct apple80211_wcl_voluntary_network_disconnect;
struct apple80211_wow_parameter_data;
struct p2pStatusForScan;

// clang-format off
#define RWLN_REQUESTS(X) \
	X(ANSWER, getSSID, apple80211_ssid_data *) /* 453 */ \
	X(ANSWER, getAUTH_TYPE, apple80211_authtype_data *) /* 454 */ \
	X(ANSWER, getCHANNEL, apple80211_channel_data *) /* 455 */ \
	X(ANSWER, getPOWERSAVE, apple80211_powersave_data *) /* 456 */ \
	X(REFUSE, getTXPOWER, apple80211_txpower_data *) /* 457 */ \
	X(ANSWER, getRATE, apple80211_rate_data *) /* 458 */ \
	X(ANSWER, getBSSID, apple80211_bssid_data *) /* 459 */ \
	X(ANSWER, getSCAN_RESULT, apple80211_scan_result *) /* 460 */ \
	X(ANSWER, getSTATE, apple80211_state_data *) /* 461 */ \
	X(ANSWER, getPHY_MODE, apple80211_phymode_data *) /* 462 */ \
	X(ANSWER, getOP_MODE, apple80211_opmode_data *) /* 463 */ \
	X(ANSWER, getRSSI, apple80211_rssi_data *) /* 464 */ \
	X(ANSWER, getNOISE, apple80211_noise_data *) /* 465 */ \
	X(ANSWER, getSUPPORTED_CHANNELS, apple80211_sup_channel_data *) /* 466 */ \
	X(REFUSE, getLOCALE, apple80211_locale_data *) /* 467 */ \
	X(REFUSE, getDEAUTH, apple80211_deauth_data *) /* 468 */ \
	X(REFUSE, getRATE_SET, apple80211_rate_set_data *) /* 469 */ \
	X(REFUSE, getDTIM_INT, apple80211_dtim_int_data *) /* 470 */ \
	X(REFUSE, getSTATION_LIST, apple80211_sta_data *) /* 471 */ \
	X(ANSWER, getRSN_IE, apple80211_rsn_ie_data *) /* 472 */ \
	X(ANSWER, getAP_IE_LIST, apple80211_ap_ie_data *) /* 473 */ \
	X(REFUSE, getSTATS, apple80211_stats_data *) /* 474 */ \
	X(ANSWER, getASSOCIATION_STATUS, apple80211_assoc_status_data *) /* 475 */ \
	X(ANSWER, getGUARD_INTERVAL, apple80211_guard_interval_data *) /* 476 */ \
	X(ANSWER, getMCS, apple80211_mcs_data *) /* 477 */ \
	X(REFUSE, getMCS_INDEX_SET, apple80211_mcs_index_set_data *) /* 478 */ \
	X(REFUSE, getWOW_PARAMETERS, apple80211_wow_parameter_data *) /* 479 */ \
	X(REFUSE, getWOW_ENABLED, apple80211_state_data *) /* 480 */ \
	X(REFUSE, getPID_LOCK, apple80211_state_data *) /* 481 */ \
	X(REFUSE, getSTA_IE_LIST, apple80211_sta_ie_data *) /* 482 */ \
	X(REFUSE, getSTA_STATS, apple80211_sta_stats_data *) /* 483 */ \
	X(REFUSE, getBT_COEX_FLAGS, apple80211_state_data *) /* 484 */ \
	X(ANSWER, getCURRENT_NETWORK, apple80211_scan_result *) /* 485 */ \
	X(REFUSE, getRSSI_BOUNDS, apple80211_rssi_bounds_data *) /* 486 */ \
	X(REFUSE, getPOWER_DEBUG_INFO, apple80211_power_debug_info *) /* 487 */ \
	X(DIRECT, getHT_CAPABILITY, apple80211_ht_capability *) /* 488 */ \
	X(ANSWER, getLINK_CHANGED_EVENT_DATA, apple80211_link_changed_event_data *) /* 489 */ \
	X(REFUSE, getEXTENDED_STATS, apple80211_extended_stats *) /* 490 */ \
	X(REFUSE, getBEACON_PERIOD, apple80211_beacon_period_data *) /* 491 */ \
	X(REFUSE, getVHT_MCS_INDEX_SET, apple80211_vht_mcs_index_set_data *) /* 492 */ \
	X(ANSWER, getMCS_VHT, apple80211_mcs_vht_data *) /* 493 */ \
	X(REFUSE, getGAS_RESULTS, apple80211_gas_result_t *) /* 494 */ \
	X(DIRECT, getCHANNELS_INFO, apple80211_channels_info *) /* 495 */ \
	X(DIRECT, getVHT_CAPABILITY, apple80211_vht_capability *) /* 496 */ \
	X(REFUSE, getBGSCAN_CACHE_RESULTS, apple80211_bgscan_cached_network_data_list *) /* 497 */ \
	X(REFUSE, getROAM_PROFILE, apple80211_roam_profile_band_data *) /* 498 */ \
	X(REFUSE, getCHIP_COUNTER_STATS, apple80211_chip_stats *) /* 499 */ \
	X(REFUSE, getDBG_GUARD_TIME_PARAMS, apple80211_dbg_guard_time_params *) /* 500 */ \
	X(REFUSE, getLEAKY_AP_STATS_MODE, apple80211_leaky_ap_setting *) /* 501 */ \
	X(REFUSE, getCOUNTRY_CHANNELS, apple80211_country_channel_data *) /* 502 */ \
	X(REFUSE, getPRIVATE_MAC, apple80211_private_mac_data *) /* 503 */ \
	X(REFUSE, getRANGING_ENABLE, apple80211_ranging_enable_request_t *) /* 504 */ \
	X(REFUSE, getRANGING_START, apple80211_ranging_start_request_t *) /* 505 */ \
	X(REFUSE, getAWDL_RSDB_CAPS, apple80211_rsdb_capability *) /* 506 */ \
	X(REFUSE, getTKO_PARAMS, apple80211_tko_params *) /* 507 */ \
	X(REFUSE, getTKO_DUMP, apple80211_tko_dump *) /* 508 */ \
	X(ANSWER, getHW_SUPPORTED_CHANNELS, apple80211_sup_channel_data *) /* 509 */ \
	X(REFUSE, getBTCOEX_PROFILE, apple80211_btcoex_profile *) /* 510 */ \
	X(REFUSE, getBTCOEX_PROFILE_ACTIVE, apple80211_btcoex_profile_active_data *) /* 511 */ \
	X(REFUSE, getTRAP_INFO, apple80211_trap_info_data *) /* 512 */ \
	X(REFUSE, getTHERMAL_INDEX, apple80211_thermal_index_t *) /* 513 */ \
	X(REFUSE, getMAX_NSS_FOR_AP, apple80211_btcoex_max_nss_for_ap_data *) /* 514 */ \
	X(REFUSE, getBTCOEX_2G_CHAIN_DISABLE, apple80211_btcoex_2g_chain_disable *) /* 515 */ \
	X(REFUSE, getPOWER_BUDGET, apple80211_power_budget_t *) /* 516 */ \
	X(REFUSE, getOFFLOAD_TCPKA_ENABLE, apple80211_offload_tcpka_enable_t *) /* 517 */ \
	X(REFUSE, getRANGING_CAPS, apple80211_ranging_capabilities_t *) /* 518 */ \
	X(REFUSE, getSUPPRESS_SCANS, apple80211_suppress_scans_t *) /* 519 */ \
	X(REFUSE, getHOST_AP_MODE_HIDDEN, apple80211_host_ap_mode_hidden_t *) /* 520 */ \
	X(REFUSE, getLQM_CONFIG, apple80211_lqm_config_t *) /* 521 */ \
	X(REFUSE, getTRAP_CRASHTRACER_MINI_DUMP, apple80211_trap_mini_dump_data *) /* 522 */ \
	X(REFUSE, getHE_CAPABILITY, apple80211_he_capability *) /* 523 */ \
	X(REFUSE, getBEACON_INFO, apple80211_beacon_info_t *) /* 524 */ \
	X(REFUSE, getSOFTAP_PARAMS, apple80211_softap_params *) /* 525 */ \
	X(REFUSE, getCHIP_POWER_RANGE, apple80211_chip_power_limit *) /* 526 */ \
	X(REFUSE, getSOFTAP_STATS, apple80211_softap_stats *) /* 527 */ \
	X(REFUSE, getNSS, apple80211_nss_data *) /* 528 */ \
	X(ANSWER, getHW_ADDR, apple80211_hw_mac_address *) /* 529 */ \
	X(REFUSE, getHE_MCS_INDEX_SET, apple80211_he_mcs_index_set_data *) /* 530 */ \
	X(REFUSE, getCHIP_DIAGS, appl80211_chip_diags_data *) /* 531 */ \
	X(REFUSE, getHP2P_CTRL, apple80211_hp2p_ctrl *) /* 532 */ \
	X(REFUSE, getREQUEST_BSS_BLACKLIST, void *) /* 533 */ \
	X(REFUSE, getASSOC_READY_STATUS, apple80211_assoc_ready *) /* 534 */ \
	X(REFUSE, getTXRX_CHAIN_INFO, apple80211_txrx_chain_info *) /* 535 */ \
	X(REFUSE, getMIMO_STATUS, apple80211_mimo_status *) /* 536 */ \
	X(REFUSE, getCUR_PMK, apple80211_pmk *) /* 537 */ \
	X(REFUSE, getDYNSAR_DETAIL, apple80211_dynsar_detail *) /* 538 */ \
	X(REFUSE, getRANDOMISATION_STATUS, apple80211_mac_randomisation_status *) /* 539 */ \
	X(REFUSE, getCOUNTRY_CHANNELS_INFO, apple80211_channels_info *) /* 540 */ \
	X(REFUSE, getLQM_SUMMARY, apple80211_lqm_summary *) /* 541 */ \
	X(REFUSE, getCOLOCATED_NETWORK_SCOPE_ID, apple80211_colocated_network_scope_id *) /* 542 */ \
	X(REFUSE, getBEACON_SCAN_CACHE_REQ, apple80211_scan_result *) /* 543 */ \
	X(REFUSE, getSLOW_WIFI_FEATURE_ENABLED, apple80211_slow_wifi_feature_enabled *) /* 544 */ \
	X(REFUSE, getCCA, apple80211_interface_cca_data *) /* 545 */ \
	X(REFUSE, getRX_RATE, apple80211_rate_data *) /* 546 */ \
	X(REFUSE, getTIMESYNC_INFO, apple80211_timesync_info *) /* 547 */ \
	X(REFUSE, getSENSING_DATA, apple80211_sensing_data_t *) /* 548 */ \
	X(REFUSE, getCOUNTRY_BAND_SUPPORT, apple80211_country_band_support *) /* 549 */ \
	X(REFUSE, getWCL_FW_HOT_CHANNELS, apple80211_fw_hot_channels *) /* 550 */ \
	X(REFUSE, getWCL_LOW_LATENCY_INFO, apple80211_low_latency_info *) /* 551 */ \
	X(REFUSE, getWCL_BSS_INFO, apple80211_beacon_msg *) /* 552 */ \
	X(REFUSE, getWCL_TRAFFIC_COUNTERS, apple80211_wcl_traffic_counters *) /* 553 */ \
	X(REFUSE, getWCL_GET_TX_BLANKING_STATUS, uint32_t *) /* 554 */ \
	X(REFUSE, getSSID_TRANSITION_SUPPORT, apple80211_ssid_transition_feature_enabled *) /* 555 */ \
	X(REFUSE, getWCL_VALID_CHANNEL_COUNT, unsigned long *) /* 556 */ \
	X(REFUSE, getWCL_P2P_STATUS_FOR_SCAN, p2pStatusForScan *) /* 557 */ \
	X(REFUSE, getWCL_CHANNELS_INFO, apple80211ChannelInfo *) /* 558 */ \
	X(REFUSE, getP2P_STEERING_METRIC, apple80211_p2p_steering_metrics *) /* 559 */ \
	X(REFUSE, getRSN_XE, apple80211_rsn_xe_data *) /* 560 */ \
	X(REFUSE, getSIB_COEX_STATUS, apple80211_sib_coex_status *) /* 561 */ \
	X(REFUSE, getWCL_EXTENDED_BSS_INFO, apple80211_extended_bss_info *) /* 562 */ \
	X(REFUSE, getWCL_LOW_LATENCY_INFO_STATS, apple80211_wcl_low_latency_stats *) /* 563 */ \
	X(REFUSE, getWCL_BGSCAN_CACHE_RESULT, apple80211_bgscan_cached_network_data_list *) /* 564 */ \
	X(REFUSE, getWIFI_NOISE_PER_ANT, apple80211_noise_per_ant_t *) /* 565 */ \
	X(REFUSE, getBLOCKED_BANDS, apple80211_blocked_bands *) /* 566 */ \
	X(REFUSE, setSSID, apple80211_ssid_data *) /* 567 */ \
	X(REFUSE, setAUTH_TYPE, apple80211_authtype_data *) /* 568 */ \
	X(REFUSE, setCIPHER_KEY, apple80211_key *) /* 569 */ \
	X(REFUSE, setCHANNEL, apple80211_channel_data *) /* 570 */ \
	X(REFUSE, setPOWERSAVE, apple80211_powersave_data *) /* 571 */ \
	X(REFUSE, setTXPOWER, apple80211_txpower_data *) /* 572 */ \
	X(REFUSE, setRATE, apple80211_rate_data *) /* 573 */ \
	X(ANSWER, setSCAN_REQ, apple80211_scan_data *) /* 574 */ \
	X(ANSWER, setASSOCIATE, apple80211_assoc_data *) /* 575 */ \
	X(ANSWER, setDISASSOCIATE, apple80211_disassoc_data *) /* 576 */ \
	X(REFUSE, setIBSS_MODE, apple80211_network_data *) /* 577 */ \
	X(REFUSE, setHOST_AP_MODE, apple80211_network_data *) /* 578 */ \
	X(REFUSE, setAP_MODE, apple80211_apmode_data *) /* 579 */ \
	X(REFUSE, setDEAUTH, apple80211_deauth_data *) /* 580 */ \
	X(REFUSE, setTX_ANTENNA, void *) /* 581 */ \
	X(REFUSE, setANTENNA_DIVERSITY, void *) /* 582 */ \
	X(REFUSE, setRSN_IE, apple80211_rsn_ie_data *) /* 583 */ \
	X(REFUSE, setBACKGROUND_SCAN, apple80211_bgscan_data *) /* 584 */ \
	X(REFUSE, setWOW_PARAMETERS, apple80211_wow_parameter_data *) /* 585 */ \
	X(REFUSE, setWOW_ENABLED, apple80211_state_data *) /* 586 */ \
	X(REFUSE, setPID_LOCK, apple80211_state_data *) /* 587 */ \
	X(REFUSE, setSTA_AUTHORIZE, apple80211_sta_authorize_data *) /* 588 */ \
	X(REFUSE, setSTA_DISASSOCIATE, apple80211_sta_disassoc_data *) /* 589 */ \
	X(REFUSE, setSTA_DEAUTH, apple80211_sta_disassoc_data *) /* 590 */ \
	X(REFUSE, setRSN_CONF, apple80211_rsn_conf_data *) /* 591 */ \
	X(REFUSE, setIE, apple80211_ie_data *) /* 592 */ \
	X(REFUSE, setWOW_TEST, apple80211_wow_test_data *) /* 593 */ \
	X(ANSWER, setSCANCACHE_CLEAR, void *) /* 594 */ \
	X(DIRECT, setVIRTUAL_IF_CREATE, apple80211_virt_if_create_data *) /* 595 */ \
	X(REFUSE, setBT_COEX_FLAGS, apple80211_state_data *) /* 596 */ \
	X(REFUSE, setROAM, apple80211_sta_roam_data *) /* 597 */ \
	X(REFUSE, setHT_CAPABILITY, apple80211_ht_capability *) /* 598 */ \
	X(REFUSE, setAWDL_FORCED_ROAM_CONFIG, apple80211_awdl_forced_roam_config *) /* 599 */ \
	X(REFUSE, setOFFLOAD_ARP, apple80211_offload_arp_data *) /* 600 */ \
	X(REFUSE, setOFFLOAD_NDP, apple80211_offload_ndp_data *) /* 601 */ \
	X(REFUSE, setOFFLOAD_SCAN, apple80211_offload_scan_data *) /* 602 */ \
	X(REFUSE, setGAS_REQ, apple80211_gas_query_t *) /* 603 */ \
	X(REFUSE, setGAS_START, apple80211_gas_query_t *) /* 604 */ \
	X(REFUSE, setGAS_SET_PEER, apple80211_gas_peer_t *) /* 605 */ \
	X(REFUSE, setVHT_CAPABILITY, apple80211_vht_capability *) /* 606 */ \
	X(REFUSE, setROAM_PROFILE, apple80211_roam_profile_band_data *) /* 607 */ \
	X(REFUSE, setAWDL_ENABLE_ROAMING, void *) /* 608 */ \
	X(REFUSE, setDBG_GUARD_TIME_PARAMS, apple80211_dbg_guard_time_params *) /* 609 */ \
	X(REFUSE, setLEAKY_AP_STATS_MODE, apple80211_leaky_ap_setting *) /* 610 */ \
	X(REFUSE, setPRIVATE_MAC, apple80211_private_mac_data *) /* 611 */ \
	X(REFUSE, setRESET_CHIP, apple80211_reset_command *) /* 612 */ \
	X(REFUSE, setCRASH, apple80211_crash_command *) /* 613 */ \
	X(REFUSE, setRANGING_ENABLE, apple80211_ranging_enable_request_t *) /* 614 */ \
	X(REFUSE, setRANGING_START, apple80211_ranging_start_request_t *) /* 615 */ \
	X(REFUSE, setRANGING_AUTHENTICATE, apple80211_ranging_authenticate_request_t *) /* 616 */ \
	X(REFUSE, setTKO_PARAMS, apple80211_tko_params *) /* 617 */ \
	X(REFUSE, setBTCOEX_PROFILE, apple80211_btcoex_profile *) /* 618 */ \
	X(REFUSE, setBTCOEX_PROFILE_ACTIVE, apple80211_btcoex_profile_active_data *) /* 619 */ \
	X(REFUSE, setTHERMAL_INDEX, apple80211_thermal_index_t *) /* 620 */ \
	X(REFUSE, setBTCOEX_2G_CHAIN_DISABLE, apple80211_btcoex_2g_chain_disable *) /* 621 */ \
	X(REFUSE, setPOWER_BUDGET, apple80211_power_budget_t *) /* 622 */ \
	X(REFUSE, setOFFLOAD_TCPKA_ENABLE, apple80211_offload_tcpka_enable_t *) /* 623 */ \
	X(REFUSE, setSUPPRESS_SCANS, apple80211_suppress_scans_t *) /* 624 */ \
	X(REFUSE, setHOST_AP_MODE_HIDDEN, apple80211_host_ap_mode_hidden_t *) /* 625 */ \
	X(REFUSE, setLQM_CONFIG, apple80211_lqm_config_t *) /* 626 */ \
	X(REFUSE, setSOFTAP_PARAMS, apple80211_softap_params *) /* 627 */ \
	X(REFUSE, setSOFTAP_TRIGGER_CSA, apple80211_softap_csa_params *) /* 628 */ \
	X(REFUSE, setSOFTAP_WIFI_NETWORK_INFO_IE, apple80211_softap_wifi_network_info *) /* 629 */ \
	X(REFUSE, setBTCOEX_DISABLE_ULOFDMA, uint32_t *) /* 630 */ \
	X(REFUSE, setSCAN_CONTROL, apple80211_scan_control_params *) /* 631 */ \
	X(ACCEPT, setUSB_HOST_NOTIFICATION, apple80211_usb_host_notification_data *) /* 632 */ \
	X(ANSWER, setSET_MAC_ADDRESS, apple80211_set_mac_address *) /* 633 */ \
	X(REFUSE, setHP2P_CTRL, apple80211_hp2p_ctrl *) /* 634 */ \
	X(ANSWER, setABORT_SCAN, apple80211_abort_scan *) /* 635 */ \
	X(REFUSE, setSET_PROPERTY, apple80211_set_property_unserialized_data *) /* 636 */ \
	X(REFUSE, setROAM_CACHE_UPDATE, apple80211_roam_cache_data *) /* 637 */ \
	X(REFUSE, setPM_MODE, apple80211_pm_mode *) /* 638 */ \
	X(REFUSE, setSET_WIFI_ASSERTION_STATE, apple80211_wifi_assertion_data *) /* 639 */ \
	X(REFUSE, setREASSOCIATE_WITH_CORECAPTURE, apple80211_capture_debug_info_t *) /* 640 */ \
	X(REFUSE, setLINKDOWN_DEBOUNCE_STATUS, apple80211_linkdown_debounce_status *) /* 641 */ \
	X(REFUSE, setSOFTAP_EXTENDED_CAPABILITIES_IE, apple80211_softap_extended_capabilities_info *) /* 642 */ \
	X(REFUSE, setREALTIME_QOS_MSCS, apple80211_state_data *) /* 643 */ \
	X(REFUSE, setSENSING_ENABLE, apple80211_sensing_enable_t *) /* 644 */ \
	X(REFUSE, setSENSING_DISABLE, apple80211_sensing_disable_t *) /* 645 */ \
	X(REFUSE, setNANPHS_ASSOCIATION, apple80211_nan_link_association_info *) /* 646 */ \
	X(REFUSE, setNANPHS_TERMINATED, apple80211_nan_link_association_info *) /* 647 */ \
	X(REFUSE, set6G_MODE, apple80211_6G_mode *) /* 648 */ \
	X(REFUSE, setWCL_LEAVE_NETWORK, apple80211_leave_network *) /* 649 */ \
	X(REFUSE, setWCL_REASSOC, apple80211_reassoc *) /* 650 */ \
	X(REFUSE, setWCL_SET_ROAM_LOCK, apple80211_set_roam_lock *) /* 651 */ \
	X(REFUSE, setWCL_ROAM_PROFILE_CONFIG, apple80211_roam_profile_config *) /* 652 */ \
	X(REFUSE, setWCL_ROAM_PROFILE_CONFIGV1, apple80211_roam_profile_configV1 *) /* 653 */ \
	X(REFUSE, setWCL_ROAM_USER_CACHE, apple80211_user_roam_cache *) /* 654 */ \
	X(REFUSE, setWCL_SET_MULTI_AP_ENV, apple80211_set_multi_ap_env *) /* 655 */ \
	X(REFUSE, setWCL_SCAN_ABORT, void *) /* 656 */ \
	X(REFUSE, setWCL_REAL_TIME_MODE, apple80211_wcl_real_time_mode *) /* 657 */ \
	X(REFUSE, setWCL_GARP_MODE, apple80211_wcl_garp_mode *) /* 658 */ \
	X(REFUSE, setWCL_JOIN_ABORT, void *) /* 659 */ \
	X(REFUSE, setWCL_TRIGGER_CC, triggerCC *) /* 660 */ \
	X(REFUSE, setWCL_SCAN_REQ, apple80211ScanRequest *) /* 661 */ \
	X(REFUSE, setWCL_ASSOCIATE, apple80211_assoc_candidates *) /* 662 */ \
	X(REFUSE, setWCL_PROTECT_IP, apple80211_wcl_protect_ip_mode *) /* 663 */ \
	X(REFUSE, setWCL_LINK_UP_DONE, void *) /* 664 */ \
	X(REFUSE, setWCL_SET_SCAN_HOME_AWAY_TIME, scanHomeAndAwayTime *) /* 665 */ \
	X(REFUSE, setWCL_VOLUNTARY_NETWORK_DISCONNECT, apple80211_wcl_voluntary_network_disconnect *) /* 666 */ \
	X(REFUSE, setWCL_LINK_STATE_UPDATE, apple80211_wcl_update_link_state *) /* 667 */ \
	X(REFUSE, setSLOW_WIFI_RECOVERY, void *) /* 668 */ \
	X(REFUSE, setRSN_XE, apple80211_rsn_xe_data *) /* 669 */ \
	X(REFUSE, setWCL_ULOFDMA_STATE, apple80211_wcl_ulofdma_state *) /* 670 */ \
	X(REFUSE, setWCL_ACTION_FRAME, apple80211_wcl_action_frame *) /* 671 */ \
	X(REFUSE, setWCL_REAL_TIME_POLICY, apple80211_wcl_real_time_policy *) /* 672 */ \
	X(REFUSE, setGAS_ABORT, void *) /* 673 */ \
	X(ACCEPT, setOS_FEATURE_FLAGS, apple80211_feature_flags *) /* 674 */ \
	X(REFUSE, setDHCP_RENEWAL_DATA, apple80211_dhcp_renewal_data *) /* 675 */ \
	X(REFUSE, setMOVING_NETWORK, apple80211_network_flags *) /* 676 */ \
	X(REFUSE, setBATTERY_POWERSAVE_CONFIG, apple80211_battery_ps_config *) /* 677 */ \
	X(REFUSE, setMIMO_CONFIG, apple80211_mimo_config *) /* 678 */ \
	X(REFUSE, setWCL_CONFIG_BG_MOTIONPROFILE, apple80211_bg_motion_profile *) /* 679 */ \
	X(REFUSE, setWCL_CONFIG_BG_NETWORK, apple80211_bg_network *) /* 680 */ \
	X(REFUSE, setWCL_CONFIG_BGSCAN, apple80211_bg_scan *) /* 681 */ \
	X(REFUSE, setWCL_CONFIG_BG_PARAMS, apple80211_bg_params *) /* 682 */ \
	X(REFUSE, setBLOCKED_BANDS, apple80211_blocked_bands *) /* 683 */
// clang-format on
