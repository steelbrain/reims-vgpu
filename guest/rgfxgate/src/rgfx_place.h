// The order of the boot-time install's steps on a full system
// (RgfxGateInstall.cpp's leaveOldPlace, installBundle and placeBundle): a tree
// an earlier build placed elsewhere comes back to the bundle's path, the bundle
// is built in a staging sibling and swapped over the live tree at the bundle's
// path, then moved to its place under /System, with a symbolic link at the
// bundle's path naming it. Every step keeps a whole bundle where Metal looks for
// it: an install that fails leaves the old tree, and the pass then puts it back
// in its place.
//
// No kernel or Graft dependency: the steps take the file system as a
// parameter, which the kext gives its VNOP calls and the native tests
// (tests/place_test.cpp) a real directory, so the tests run the exact order the
// kext runs.
//
// `Fs` gives the file system:
//   RgfxPlaceNode node(const char *path);    // what path names, a final link not followed
//   bool unlink(const char *path);           // remove the link at path itself; whether it is gone
//   bool rename(const char *from, const char *to, bool swap);  // neither end followed; swap
//       exchanges two existing nodes, else `from` replaces `to`, which need not exist
//   int symlink(const char *path, const char *target);  // 0, or the errno
//   void removeTree(const char *root);       // the tree at root, root included (rgfx_tree.h)
//   bool ensureDir(const char *path);        // whether the directory exists afterwards
//   bool stage(const char *root);            // the whole bundle built and tagged under root
//   void tagLink(const char *path);          // the link's storage class and restricted flag
//   void tagDir(const char *path);           // a directory's, the container's and the place's
//   bool writable(const char *path);         // whether the volume path resolves to (its nearest
//       existing ancestor's, where it does not exist) takes writes: the kext's writes go below
//       the VFS, which skips the read-only check, so the steps ask before writing in the place
//   void note(RgfxPlaceNote what, int err);  // a line of the install's log
#pragma once

// What a path names, as a lookup that does not follow a final symbolic link
// sees it.
enum RgfxPlaceNode { kRgfxPlaceAbsent = 0, kRgfxPlaceDir, kRgfxPlaceLink, kRgfxPlaceOther };

// The steps' log lines (RgfxGateInstall.cpp gives each its words).
enum RgfxPlaceNote {
	kRgfxNoteLinkInPlace,      // the pass found the link in place and only tagged it
	kRgfxNoteNothingToPlace,   // no tree at the bundle's path: nothing moved
	kRgfxNotePlaceDirNotMade,  // the place's directory could not be made
	kRgfxNoteTreeNotMoved,     // the tree did not move to its place
	kRgfxNoteLinkFailed,       // the link could not be made (err): the tree went back
	kRgfxNotePlaced,           // the tree is in its place, linked from the bundle's path
	kRgfxNoteLinkStays,        // the link could not be removed: no install
	kRgfxNoteTreeBack,         // the placed tree is back at the bundle's path for the install
	kRgfxNoteTreeNotBack,      // the placed tree did not move back: the link is made again, no install
	kRgfxNoteStagedOverLink,   // a link at the bundle's path when the staged tree was to go in: no rename
	kRgfxNotePlaceReadOnly,    // the place is on a read-only volume: the tree stays at the bundle's path
	kRgfxNotePlacedReadOnly,   // the placed tree is on a read-only volume: it does not move back, no install
	kRgfxNoteOldPlaceLeft,     // the old place is removed (a tree Metal found there moved back first)
	kRgfxNoteOldPlaceStays,    // the old place's tree did not move back: the old place and the link stay
	kRgfxNoteOldPlaceNotGone,  // the old place could not be removed whole
};

// Undo the placement before an install writes at the bundle's path: remove the
// link, then move the placed tree back to the bundle's path, so the install's
// swap exchanges it whole as on a system never placed, and an install that
// fails leaves it there. A placed tree with nothing at the bundle's path (a
// pass that ended between placing's move and its link) moves back the same
// way. False, with the placement as it was, where the link cannot be removed
// or the tree cannot move back, a placed tree on a read-only volume among
// them: the install then stages nothing.
template <typename Fs>
static inline bool rgfx_unplace(Fs &fs, const char *bundle, const char *placed) {
	const RgfxPlaceNode at = fs.node(bundle);
	const bool linked = at == kRgfxPlaceLink;
	// A placed tree that would move back from a read-only volume: nothing changes,
	// the link included, before any write.
	if ((linked || at == kRgfxPlaceAbsent) && fs.node(placed) == kRgfxPlaceDir && !fs.writable(placed)) {
		fs.note(kRgfxNotePlacedReadOnly, 0);
		return false;
	}
	if (linked && (!fs.unlink(bundle) || fs.node(bundle) != kRgfxPlaceAbsent)) {
		fs.note(kRgfxNoteLinkStays, 0);
		return false;
	}
	if (fs.node(bundle) != kRgfxPlaceAbsent || fs.node(placed) != kRgfxPlaceDir)
		return true;
	if (fs.rename(placed, bundle, false)) {
		fs.note(kRgfxNoteTreeBack, 0);
		return true;
	}
	if (linked && fs.symlink(bundle, placed) == 0)
		fs.tagLink(bundle);
	fs.note(kRgfxNoteTreeNotBack, 0);
	return false;
}

// Install or replace the bundle at `bundle`: undo the placement, build and tag
// the whole tree at `stage`, then put it in with one rename, exchanging it with
// a live tree (swap) or moving it in where there is none, and drop whatever
// remains at `stage` (the old tree after a swap, the staged one after a
// failure). The container `container` is made first and tagged last. Whether
// the new tree is at `bundle` afterwards; where it is not, the old tree, if
// there was one, still is.
template <typename Fs>
static inline bool rgfx_install(Fs &fs, const char *container, const char *bundle,
                                const char *stage, const char *placed) {
	bool ok = fs.ensureDir(container);
	if (ok)
		ok = rgfx_unplace(fs, bundle, placed);
	if (ok) {
		// Clear a staging tree a crashed earlier install may have left.
		fs.removeTree(stage);
		ok = fs.stage(stage);
	}
	if (ok) {
		const RgfxPlaceNode live = fs.node(bundle);
		if (live == kRgfxPlaceLink || live == kRgfxPlaceOther) {
			fs.note(kRgfxNoteStagedOverLink, 0);
			ok = false;
		} else {
			ok = fs.rename(stage, bundle, live == kRgfxPlaceDir);
		}
	}
	fs.removeTree(stage);
	fs.tagDir(container);
	return ok;
}

// Put the tree at `bundle` in its place: move it to `placed`, in `placeDir`,
// and make a link at `bundle` naming it. A link already at `bundle` is only
// tagged again; with no tree at `bundle`, nothing moves, and a tree at `placed`
// stays. Where `placeDir` is on a read-only volume, nothing is written there
// and the tree stays at `bundle`. Where the link cannot be made, the tree moves
// back to `bundle`.
template <typename Fs>
static inline void rgfx_place(Fs &fs, const char *placeDir, const char *bundle, const char *placed) {
	const RgfxPlaceNode at = fs.node(bundle);
	if (at == kRgfxPlaceLink) {
		fs.tagLink(bundle);
		fs.note(kRgfxNoteLinkInPlace, 0);
		return;
	}
	if (at != kRgfxPlaceDir) {
		fs.note(kRgfxNoteNothingToPlace, 0);
		return;
	}
	if (!fs.writable(placeDir)) {
		fs.note(kRgfxNotePlaceReadOnly, 0);
		return;
	}
	if (!fs.ensureDir(placeDir)) {
		fs.note(kRgfxNotePlaceDirNotMade, 0);
		return;
	}
	fs.removeTree(placed);
	if (!fs.rename(bundle, placed, false)) {
		fs.note(kRgfxNoteTreeNotMoved, 0);
		return;
	}
	const int err = fs.symlink(bundle, placed);
	if (err != 0) {
		fs.note(kRgfxNoteLinkFailed, err);
		fs.rename(placed, bundle, false);
		return;
	}
	fs.tagLink(bundle);
	fs.tagDir(placeDir);
	fs.note(kRgfxNotePlaced, 0);
}

// Leave the place an earlier build put the tree in, `oldDir`, before the pass
// installs and places: where Metal finds that tree, `oldPlaced`, through the
// link at `bundle` (no tree at `bundle` and none at `placed`, the place of this
// build), it moves back to `bundle` as rgfx_unplace moves a placed tree, so the
// pass goes on as on a system never placed and places it in `placed`; then
// `oldDir` is removed whole, a tree that stayed there with it. Nothing changes
// where `oldDir` is absent or on a read-only volume. Where the tree cannot move
// back, the link and `oldDir` stay as they were, and Metal still finds the tree
// there.
template <typename Fs>
static inline void rgfx_leave_old_place(Fs &fs, const char *bundle, const char *placed,
                                        const char *oldDir, const char *oldPlaced) {
	if (fs.node(oldDir) == kRgfxPlaceAbsent || !fs.writable(oldDir))
		return;
	if (fs.node(oldPlaced) == kRgfxPlaceDir && fs.node(bundle) != kRgfxPlaceDir &&
	    fs.node(placed) != kRgfxPlaceDir && !rgfx_unplace(fs, bundle, oldPlaced)) {
		fs.note(kRgfxNoteOldPlaceStays, 0);
		return;
	}
	fs.removeTree(oldDir);
	fs.note(fs.node(oldDir) == kRgfxPlaceAbsent ? kRgfxNoteOldPlaceLeft : kRgfxNoteOldPlaceNotGone, 0);
}
