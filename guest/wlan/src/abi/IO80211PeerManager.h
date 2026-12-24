// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2026 thanhnndev and contributors. The notice and licence text are in NOTICE, beside
// this file, which says where this one is from.
//
// The family's keeper of an interface's peers (macOS 26.7 and 15.8, x86-64): the two exported methods
// the kext calls, neither of them virtual. It is held by pointer, so nothing here gives its size, and
// IO80211SkywalkInterface::getPeerManager() gives it: an AWDL interface's getP2PSkywalkPeerMgr() is
// null. Both take the time of the last frame to or from one peer, by mach_absolute_time(): the family
// switches AWDL off where it sees none.

#pragma once

#include "Release.h"

#if RWLN_AWDL

class IO80211PeerManager {
public:
	void setLastUnicastRxLinkActivity(unsigned long long time);
	void setLastUnicastTxLinkActivity(unsigned long long time);
};

#endif
