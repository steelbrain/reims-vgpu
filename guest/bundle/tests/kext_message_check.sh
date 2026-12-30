#!/bin/bash
# kext_message_check.sh SRC: that the bundle hands the kext a message in one place
# (kRgfxAccelMethodSubmit in rgfxKextSubmitMessage, RgfxMetalDevice.mm), which takes an
# RgfxKextMessage: a second call could drop a message too large for the control ring, where that
# one finds it a block or logs that it cannot go. Part of `make test`.
set -euo pipefail
calls=$(grep -rnw kRgfxAccelMethodSubmit "$1" | grep -vE '^[^:]+:[0-9]+:[[:space:]]*(//|\*)' || true)
if [ "$(grep -c . <<<"$calls")" != 1 ] || ! grep -q '/RgfxMetalDevice.mm:' <<<"$calls"; then
	echo "kext_message_check: FAIL: the kext's Submit is called through rgfxKextSubmitMessage alone" \
		"(RgfxMetalDevice.mm), not here:"
	echo "$calls"
	exit 1
fi
echo "kext_message_check: one call hands the kext its messages"
