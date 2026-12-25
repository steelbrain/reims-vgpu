/*
 * The end of a scan macOS stops. Nothing here needs the kernel, so the native tests run it
 * (tests/scan_test.cpp).
 *
 * macOS stops a scan from the thread its Wi-Fi core works on, as Wi-Fi is turned off or a join
 * begins. As it hears of a scan's end it asks that same core for the networks heard, and waits. So
 * an end told from inside the request would wait for itself, and Wi-Fi with it, until the next
 * boot. The driver's next pass tells it, as a card's own answer comes later too.
 */

#pragma once

struct RwlnScanEnd {
	bool owed; // macOS stopped a scan, and is to be told of its end

	// macOS stops the scan that runs, and is inside its request.
	void stops() { owed = true; }
	// Another scan begins. The end of the one before it would be taken for this one's.
	void begins() { owed = false; }
	// The driver's next pass: whether macOS is to be told of an end now.
	bool tells()
	{
		const bool due = owed;
		owed = false;
		return due;
	}
};
