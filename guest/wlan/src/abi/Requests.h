// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// The requests an adapter's interface answers (IO80211InfraProtocol.h): 199 on macOS 26.7, 190 on
// 15.8 and 206 on 27.3, in the order of their slots. The releases have them in six runs of the same
// order; between the runs each has some of its own, and within them 27 lacks a few of 26's and has
// a few more (RWLN_TO_26 and RWLN_FROM_27). The numbers are the slots of macOS 26, from 471 on, or
// of 15, from 467 on, where only 15 has the request. What only 27 has bears no number. macOS 14's are
// in Requests14.h.
//
// RWLN_REQUESTS lists them once. What ReimsWlanInterface does with each is its first word:
// ANSWER, a method of its own; ACCEPT, taken with success, where macOS configures what the host's
// radio does by itself; REFUSE, not supported, which macOS carries on from; DIRECT, ANSWER in the
// kext with AWDL and REFUSE in the others.
//
// Nothing here needs the kernel, so the native tests read it (../../tests/requests_test.cpp).

#pragma once

#include <stdint.h>

#include "Release.h"

// What a join is given up with: macOS 15 has no type of its own for it.
#if RWLN_MACOS >= 26
struct apple80211_wcl_abort_join;
using RwlnAbortJoin = apple80211_wcl_abort_join;
#else
using RwlnAbortJoin = void;
#endif

// A request within a run that came with macOS 27, or went with it.
#if RWLN_MACOS >= 27
#define RWLN_FROM_27(X, kind, method, argument) X(kind, method, argument)
#define RWLN_TO_26(X, kind, method, argument)
#else
#define RWLN_FROM_27(X, kind, method, argument)
#define RWLN_TO_26(X, kind, method, argument) X(kind, method, argument)
#endif

// clang-format off
#define RWLN_REQUESTS_1(X) \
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
	X(DIRECT, getHT_CAPABILITY, apple80211_ht_capability *) /* 481 */ \
	X(ANSWER, getMCS_VHT, apple80211_mcs_vht_data *) /* 482 */ \
	X(ANSWER, getCHANNELS_INFO, apple80211_channels_info *) /* 483 */ \
	X(DIRECT, getVHT_CAPABILITY, apple80211_vht_capability *) /* 484 */ \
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
	X(ANSWER, getBEACON_INFO, apple80211_beacon_info_t *) /* 508 */ \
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
	RWLN_FROM_27(X, REFUSE, getSENSING_CONFIG, apple80211_sensing_config_t *) \
	X(REFUSE, getSENSING_DATA, apple80211_sensing_data_t *) /* 523 */ \
	X(REFUSE, getWCL_FW_HOT_CHANNELS, apple80211_fw_hot_channels *) /* 524 */ \
	RWLN_TO_26(X, ANSWER, getWCL_LOW_LATENCY_INFO, apple80211_low_latency_info *) /* 525 */ \
	X(ANSWER, getWCL_BSS_INFO, apple80211_beacon_msg *) /* 526 */ \
	X(ANSWER, getWCL_TRAFFIC_COUNTERS, apple80211_wcl_traffic_counters *) /* 527 */ \
	X(REFUSE, getWCL_GET_TX_BLANKING_STATUS, uint32_t *) /* 528 */ \
	X(REFUSE, getHE_COUNTERS, apple80211_he_counters_ctl *) /* 529 */ \
	X(ANSWER, getWCL_CHANNELS_INFO, apple80211ChannelInfo *) /* 530 */ \
	X(REFUSE, getRSN_XE, apple80211_rsn_xe_data *) /* 531 */ \
	X(REFUSE, getSIB_COEX_STATUS, apple80211_sib_coex_status *) /* 532 */

#define RWLN_REQUESTS_2(X) \
	X(ANSWER, getWCL_EXTENDED_BSS_INFO, apple80211_extended_bss_info *) /* 533 */ \
	X(REFUSE, getWCL_LOW_LATENCY_INFO_STATS, apple80211_wcl_low_latency_stats *) /* 534 */ \
	X(REFUSE, getWCL_BGSCAN_CACHE_RESULT, apple80211_bgscan_cached_network_data_list *) /* 535 */ \
	X(REFUSE, getWCL_WNM_OFFLOAD, apple80211_wcl_wnm_offload_t *) /* 536 */ \
	X(REFUSE, getWIFI_NOISE_PER_ANT, apple80211_noise_per_ant_t *) /* 537 */ \
	X(REFUSE, getFW_CLOCK_INFO, apple80211_fw_clock_info *) /* 538 */ \
	X(REFUSE, getTIMESYNC_STATS, apple80211_timesync_stats *) /* 539 */ \
	X(REFUSE, getSYSTEM_SLEEP_CONFIG, apple80211_system_sleep_config *) /* 540 */

#define RWLN_REQUESTS_3(X) \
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
	X(ANSWER, setVIRTUAL_IF_CREATE, apple80211_virt_if_create_data *) /* 558 */ \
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
	RWLN_TO_26(X, REFUSE, setSET_WIFI_ASSERTION_STATE, apple80211_wifi_assertion_data *) /* 588 */ \
	X(REFUSE, setREALTIME_QOS_MSCS, apple80211_state_data *) /* 589 */ \
	RWLN_FROM_27(X, REFUSE, setSENSING_CONFIG, apple80211_sensing_config_t *) \
	X(REFUSE, setSENSING_ENABLE, apple80211_sensing_enable_t *) /* 590 */ \
	RWLN_TO_26(X, REFUSE, setSENSING_DISABLE, apple80211_sensing_disable_t *) /* 591 */

#define RWLN_REQUESTS_4(X) \
	X(ANSWER, setWCL_LEAVE_NETWORK, apple80211_leave_network *) /* 592 */ \
	X(REFUSE, setWCL_REASSOC, apple80211_reassoc *) /* 593 */ \
	X(ACCEPT, setWCL_SET_ROAM_LOCK, apple80211_set_roam_lock *) /* 594 */ \
	X(REFUSE, setWCL_LEGACY_ROAM_PROFILE_CONFIG, apple80211_legacy_roam_profile_config *) /* 595 */ \
	X(REFUSE, setWCL_ROAM_PROFILE_CONFIG, apple80211_roam_profile_config *) /* 596 */ \
	X(REFUSE, setWCL_ROAM_USER_CACHE, apple80211_user_roam_cache *) /* 597 */ \
	X(ANSWER, setWCL_SCAN_ABORT, void *) /* 598 */ \
	X(REFUSE, setWCL_REAL_TIME_MODE, apple80211_wcl_real_time_mode *) /* 599 */ \
	X(ACCEPT, setWCL_ARP_MODE, apple80211_wcl_arp_mode *) /* 600 */ \
	X(ANSWER, setWCL_JOIN_ABORT, RwlnAbortJoin *) /* 601 */ \
	X(ACCEPT, setWCL_TRIGGER_CC, triggerCC *) /* 602 */ \
	X(ANSWER, setWCL_SCAN_REQ, apple80211ScanRequest *) /* 603 */ \
	X(ANSWER, setWCL_ASSOCIATE, apple80211AssocCandidates *) /* 604 */ \
	X(ACCEPT, setWCL_QOS_PARAMS, apple80211_wcl_qos_params *) /* 605 */ \
	X(ACCEPT, setWCL_LINK_UP_DONE, void *) /* 606 */ \
	X(ACCEPT, setWCL_SET_SCAN_HOME_AWAY_TIME, scanHomeAndAwayTime *) /* 607 */ \
	X(REFUSE, setVOICE_IND_STATE, apple80211_voice_ind_state *) /* 608 */

#define RWLN_REQUESTS_5(X) \
	X(REFUSE, setRSN_XE, apple80211_rsn_xe_data *) /* 609 */

#define RWLN_REQUESTS_6(X) \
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
	RWLN_FROM_27(X, REFUSE, setVIRTUAL_IF_STATE, apple80211_virtual_if_state *) \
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
	X(REFUSE, setSDB_ENABLE, apple80211_sdb_enable *) /* 663 */

#if RWLN_MACOS >= 26
#define RWLN_REQUESTS(X) \
	RWLN_REQUESTS_1(X) \
	RWLN_REQUESTS_2(X) \
	X(REFUSE, getSMARTCCA_OPMODE, apple80211_smartcca_opmode *) /* 541 */ \
	X(REFUSE, getLQM_STATISTICS, apple80211_lqm_statistics *) /* 542 */ \
	X(REFUSE, getHE_CAPABILITY, apple80211_he_capability *) /* 543 */ \
	X(REFUSE, getDEVICE_ORIENTATION, apple80211_device_orientation *) /* 544 */ \
	X(REFUSE, getACCESSORY_STATE, apple80211_device_accessory_info *) /* 545 */ \
	X(REFUSE, getP2P_DEVICE_CAPABILITY, apple80211_p2p_device_capability *) /* 546 */ \
	X(REFUSE, getPOWERTABLE_VERSION, apple80211_powertable_version_data *) /* 547 */ \
	RWLN_FROM_27(X, REFUSE, getMCS_HE, apple80211_mcs_he_data *) \
	RWLN_FROM_27(X, REFUSE, getMCS_BE, apple80211_mcs_be_data *) \
	RWLN_FROM_27(X, REFUSE, getROAM_SLEEP_HISTORY, apple80211_roam_sleep_history *) \
	RWLN_FROM_27(X, REFUSE, getSENSING_GET_INFO, apple80211_sensing_info_t *) \
	RWLN_FROM_27(X, REFUSE, getCSI_FIRMWARE_STATS, apple80211_firmware_csi_stats_t *) \
	RWLN_REQUESTS_3(X) \
	RWLN_REQUESTS_4(X) \
	RWLN_REQUESTS_5(X) \
	X(REFUSE, setMWS_ACCESSORY_POWER_LIMIT_WIFI_ENH, apple80211_mws_accessory_power_limit *) /* 610 */ \
	RWLN_REQUESTS_6(X) \
	X(REFUSE, setBTCOEX_EXT_PROFILE, apple80211_btcoex_ext_profile *) /* 664 */ \
	X(REFUSE, setDEVICE_ORIENTATION, apple80211_device_orientation *) /* 665 */ \
	X(REFUSE, setACCESSORY_STATE, apple80211_device_accessory_info *) /* 666 */ \
	X(REFUSE, setOS_ELIGIBILITY, apple80211_os_eligibility *) /* 667 */ \
	X(REFUSE, setTX_MODE_CONFIG, apple80211_tx_mode_config *) /* 668 */ \
	RWLN_TO_26(X, REFUSE, setMITIGATE_INTERFERENCE, apple80211_mitigate_interference *) /* 669 */ \
	RWLN_FROM_27(X, REFUSE, setELNA_POWER_GAIN, apple80211_elna_power_gain *) \
	RWLN_FROM_27(X, REFUSE, setBW_CHANGE, apple80211_bw_change *) \
	RWLN_FROM_27(X, REFUSE, setRC2_BT_COEX_PARAM, apple80211_rc2_bt_coex_param *)
#elif RWLN_MACOS >= 15
#define RWLN_REQUESTS(X) \
	RWLN_REQUESTS_1(X) \
	X(REFUSE, getWIFI_BT_5G_POLICY, apple80211_wifi_bt_5g_policy_t *) /* 529 */ \
	RWLN_REQUESTS_2(X) \
	RWLN_REQUESTS_3(X) \
	X(REFUSE, set6G_MODE, apple80211_6G_mode *) /* 582 */ \
	RWLN_REQUESTS_4(X) \
	X(ANSWER, setWCL_LINK_STATE_UPDATE, apple80211_wcl_update_link_state *) /* 600 */ \
	RWLN_REQUESTS_5(X) \
	X(REFUSE, setWIFI_BT_5G_POLICY, apple80211_wifi_bt_5g_policy_t *) /* 602 */ \
	RWLN_REQUESTS_6(X) \
	X(REFUSE, setMWS_ACCESSORY_POWER_LIMIT_WIFI_ENH, apple80211_mws_accessory_power_limit *) /* 656 */
#elif RWLN_MACOS >= 14
#include "Requests14.h"
#else
#include "Requests13.h"
#endif
// clang-format on

// How many there are.
#define RWLN_COUNT(kind, method, argument) +1
static constexpr uint32_t kRwlnRequests = 0 RWLN_REQUESTS(RWLN_COUNT);
#undef RWLN_COUNT
