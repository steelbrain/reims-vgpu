#!/bin/bash
# Builds oracle_events as an app bundle, OUT/OracleEvents.app (OUT defaults to /tmp/rgk-oracle/x86),
# for ARCH (x86_64 by default; arm64 for an Apple-silicon Mac or an arm64 guest): its main
# executable, Contents/MacOS/oracle_events, and the XPC service its xpc.service case sends a shared
# event's handle to, Contents/XPCServices/OracleEventsPeer.xpc (ai.aneesiqbal.oracle-events-peer),
# a process of its own that launchd starts at the first message, as an app's helper is. Both are
# oracle_events.m, the service built with OE_XPC_SERVICE. Each is signed ad hoc. Build on a Mac with
# Xcode's toolchain, never on the oracle itself; run the main executable by its path in the bundle:
#   guest/bundle/tools/oracle/oracle_events_app.sh [OUT [ARCH]]
#   OUT/OracleEvents.app/Contents/MacOS/oracle_events DEVICE [CASE...]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-/tmp/rgk-oracle/x86}
arch=${2:-x86_64}
app=$out/OracleEvents.app
svc=$app/Contents/XPCServices/OracleEventsPeer.xpc
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$svc/Contents/MacOS"
build() {
	xcrun clang -arch "$arch" -mmacosx-version-min=26.0 -fobjc-arc -Wall -framework Metal \
		-framework Foundation -framework IOKit "$here/oracle_events.m" "$@"
}
build -o "$app/Contents/MacOS/oracle_events"
# The service's main alone runs: the probe's cases are compiled in, unused.
build -DOE_XPC_SERVICE -Wno-unused-function -Wno-unused-variable \
	-o "$svc/Contents/MacOS/OracleEventsPeer"
# plist FILE IDENTIFIER EXECUTABLE PACKAGE-TYPE [MORE-KEYS]
plist() {
	cat > "$1" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleIdentifier</key>
	<string>$2</string>
	<key>CFBundleExecutable</key>
	<string>$3</string>
	<key>CFBundleName</key>
	<string>$3</string>
	<key>CFBundlePackageType</key>
	<string>$4</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleVersion</key>
	<string>1</string>
	<key>CFBundleShortVersionString</key>
	<string>1.0</string>
	<key>LSMinimumSystemVersion</key>
	<string>26.0</string>
${5:-}
</dict>
</plist>
EOF
	plutil -lint "$1" > /dev/null
}
plist "$svc/Contents/Info.plist" ai.aneesiqbal.oracle-events-peer OracleEventsPeer 'XPC!' \
	'	<key>XPCService</key>
	<dict>
		<key>ServiceType</key>
		<string>Application</string>
	</dict>'
plist "$app/Contents/Info.plist" ai.aneesiqbal.oracle-events oracle_events APPL
# The service first: the app's signature seals what its bundle holds.
codesign --force --sign - "$svc"
codesign --force --sign - "$app"
