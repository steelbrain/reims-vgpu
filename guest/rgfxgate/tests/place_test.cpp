// Native tests of the order of the boot-time install's steps on a full system
// (src/rgfx_place.h): leaving an earlier build's place, the install, the
// placement, and what each leaves where Metal looks for the bundle when a step
// fails or a pass ends early. Over real directories in a scratch directory,
// with the calls a user process has in place of the kext's VNOP calls, each of
// which a test can make fail. Build and run with `make test`.
#include "rgfx_place.h"
#include "rgfx_tree.h"

#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

std::string scratch;
std::string container, bundle, stage, placeDir, placed, oldPlaceDir, oldPlaced;

std::string read(const std::string &path) {
	FILE *f = fopen(path.c_str(), "r");
	if (f == nullptr)
		return "";
	char buf[64] = {};
	const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
	fclose(f);
	return std::string(buf, n);
}

void write(const std::string &path, const char *text) {
	FILE *f = fopen(path.c_str(), "w");
	assert(f != nullptr);
	fputs(text, f);
	fclose(f);
}

// The tree walk's file system (rgfx_tree.h), for removeTree.
struct TreeFs {
	RgfxNodeKind kind(const char *path) {
		struct stat st;
		if (lstat(path, &st) != 0)
			return kRgfxNodeAbsent;
		return S_ISDIR(st.st_mode) ? kRgfxNodeDir : kRgfxNodeFile;
	}
	bool first(const char *dir, char *name, size_t cap) {
		DIR *d = opendir(dir);
		if (d == nullptr)
			return false;
		bool found = false;
		while (struct dirent *e = readdir(d)) {
			if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0)
				continue;
			if (strlen(e->d_name) < cap) {
				strcpy(name, e->d_name);
				found = true;
			}
			break;
		}
		closedir(d);
		return found;
	}
	void remove(const char *path, RgfxNodeKind kind) {
		if (kind == kRgfxNodeDir)
			rmdir(path);
		else
			unlink(path);
	}
};

// rgfx_place.h's file system. `version` is what the next stage writes; each
// fail flag makes that call fail as the kernel's would, changing nothing (the
// stage's after writing part of the tree, as a full volume stops it).
// failOldMoveBack fails the move of the old place's tree back to the bundle's path.
// `readOnly`, where set, is a directory whose volume answers read-only: as the
// kext's writes below the VFS, this file system's writes there still succeed,
// so only the steps' own check keeps them out.
struct PosixPlace {
	const char *version = "new";
	bool failStage = false, failUnlink = false, failSwap = false, failMoveBack = false,
	     failOldMoveBack = false, failSymlink = false;
	std::string readOnly;
	std::vector<RgfxPlaceNote> notes;

	RgfxPlaceNode node(const char *path) {
		struct stat st;
		if (lstat(path, &st) != 0)
			return kRgfxPlaceAbsent;
		return S_ISDIR(st.st_mode) ? kRgfxPlaceDir : S_ISLNK(st.st_mode) ? kRgfxPlaceLink : kRgfxPlaceOther;
	}
	bool unlink(const char *path) {
		if (!failUnlink)
			::unlink(path);
		return node(path) == kRgfxPlaceAbsent;
	}
	bool rename(const char *from, const char *to, bool swap) {
		if (swap && failSwap)
			return false;
		if (failMoveBack && placed == from && bundle == to)
			return false;
		if (failOldMoveBack && oldPlaced == from && bundle == to)
			return false;
		return swap ? renamex_np(from, to, RENAME_SWAP) == 0 : ::rename(from, to) == 0;
	}
	int symlink(const char *path, const char *target) {
		if (failSymlink)
			return ENOSPC;
		return ::symlink(target, path) == 0 ? 0 : errno;
	}
	void removeTree(const char *root) {
		char p[1024];
		snprintf(p, sizeof(p), "%s", root);
		TreeFs fs;
		rgfx_tree_remove(fs, p, sizeof(p));
	}
	bool ensureDir(const char *path) {
		mkdir(path, 0755);
		return node(path) == kRgfxPlaceDir;
	}
	bool stage(const char *root) {
		if (mkdir(root, 0755) != 0)
			return false;
		const std::string r = root;
		if (mkdir((r + "/Contents").c_str(), 0755) != 0 || mkdir((r + "/Contents/MacOS").c_str(), 0755) != 0)
			return false;
		write(r + "/Contents/Info.plist", version);
		if (failStage)
			return false;
		write(r + "/Contents/MacOS/exec", version);
		return true;
	}
	void tagLink(const char *) {}
	void tagDir(const char *) {}
	bool writable(const char *path) {
		const std::string p = path;
		return readOnly.empty() || (p != readOnly && p.compare(0, readOnly.size() + 1, readOnly + "/") != 0);
	}
	void note(RgfxPlaceNote what, int) { notes.push_back(what); }

	bool noted(RgfxPlaceNote what) const {
		for (RgfxPlaceNote n : notes)
			if (n == what)
				return true;
		return false;
	}
};

// The first step of a pass on a full system: leave the earlier build's place.
void leaveOld(PosixPlace &fs) {
	rgfx_leave_old_place(fs, bundle.c_str(), placed.c_str(), oldPlaceDir.c_str(), oldPlaced.c_str());
}

// One pass on a full system as RgfxGateInstall.cpp's doInstall runs it where the bundle is
// not current: the earlier build's place left, the install, then the placement whatever the
// install's outcome.
bool pass(PosixPlace &fs) {
	leaveOld(fs);
	const bool ok = rgfx_install(fs, container.c_str(), bundle.c_str(), stage.c_str(), placed.c_str());
	rgfx_place(fs, placeDir.c_str(), bundle.c_str(), placed.c_str());
	return ok;
}

// A pass that reads the bundle current and tagged: the earlier build's place left, then the
// placement alone.
void currentPass(PosixPlace &fs) {
	leaveOld(fs);
	rgfx_place(fs, placeDir.c_str(), bundle.c_str(), placed.c_str());
}

// What Metal finds at the bundle's path, the link followed: the whole tree's
// version, or "" where there is no whole tree.
std::string found() {
	const std::string plist = read(bundle + "/Contents/Info.plist");
	const std::string exec = read(bundle + "/Contents/MacOS/exec");
	return !exec.empty() && exec == plist ? exec : "";
}

bool isLink(const std::string &path) {
	struct stat st;
	return lstat(path.c_str(), &st) == 0 && S_ISLNK(st.st_mode);
}

bool absent(const std::string &path) {
	struct stat st;
	return lstat(path.c_str(), &st) != 0;
}

// A placed system with the `version` bundle: a first install and its placement.
void placedSystem(const char *version) {
	PosixPlace fs;
	fs.version = version;
	assert(pass(fs));
	assert(isLink(bundle) && found() == version);
}

// A system an earlier build placed, with the `version` bundle: its install and its placement in
// the old place.
void oldPlacedSystem(const char *version) {
	PosixPlace fs;
	fs.version = version;
	assert(rgfx_install(fs, container.c_str(), bundle.c_str(), stage.c_str(), oldPlaced.c_str()));
	rgfx_place(fs, oldPlaceDir.c_str(), bundle.c_str(), oldPlaced.c_str());
	assert(fs.noted(kRgfxNotePlaced) && isLink(bundle) && found() == version);
	assert(read(oldPlaced + "/Contents/MacOS/exec") == version && absent(placeDir));
}

void reset() {
	char p[1024];
	snprintf(p, sizeof(p), "%s/sys", scratch.c_str());
	TreeFs fs;
	assert(rgfx_tree_remove(fs, p, sizeof(p)));
	mkdir(p, 0755);
	mkdir((scratch + "/sys/System").c_str(), 0755);
	mkdir((scratch + "/sys/Caches").c_str(), 0755);
}

} // namespace

int main() {
	char tmpl[] = "/tmp/rgfx-place-test.XXXXXX";
	assert(mkdtemp(tmpl) != nullptr);
	scratch = tmpl;
	container = scratch + "/sys/GPUBundles";
	bundle = container + "/reims-graphics.bundle";
	stage = bundle + ".new";
	placeDir = scratch + "/sys/System/ai.aneesiqbal.reims-graphics";
	placed = placeDir + "/reims-graphics.bundle";
	oldPlaceDir = scratch + "/sys/Caches/ai.aneesiqbal.reims-graphics";
	oldPlaced = oldPlaceDir + "/reims-graphics.bundle";

	// A first install: the tree goes in, then to its place, linked from the bundle's path.
	reset();
	placedSystem("old");
	assert(read(placed + "/Contents/MacOS/exec") == "old" && absent(stage));

	// A failed stage on a placed system (a full volume): the old bundle stays where Metal
	// looks, placed and linked again, and the half-staged tree is gone.
	reset();
	placedSystem("old");
	{
		PosixPlace fs;
		fs.failStage = true;
		assert(!pass(fs));
		assert(found() == "old");
		assert(isLink(bundle) && read(placed + "/Contents/MacOS/exec") == "old");
		assert(absent(stage));
	}

	// An update on a placed system: the new tree is placed and linked, and nothing else stays.
	{
		PosixPlace fs;
		assert(pass(fs));
		assert(isLink(bundle) && found() == "new");
		assert(fs.noted(kRgfxNoteTreeBack) && fs.noted(kRgfxNotePlaced));
		assert(absent(stage));
	}

	// A pass that finds the bundle current only tags the link.
	{
		PosixPlace fs;
		rgfx_place(fs, placeDir.c_str(), bundle.c_str(), placed.c_str());
		assert(fs.noted(kRgfxNoteLinkInPlace) && isLink(bundle) && found() == "new");
	}

	// The place cleared under a placed system (an update removed the placed tree): the link
	// dangles and Metal finds no bundle; the next pass, whose install the missing executable
	// asks for (installNeeded), writes the tree at the link's path, places it and links it again.
	{
		TreeFs tfs;
		char p[1024];
		snprintf(p, sizeof(p), "%s", placeDir.c_str());
		assert(rgfx_tree_remove(tfs, p, sizeof(p)));
		assert(isLink(bundle) && found().empty());
		PosixPlace fs;
		fs.version = "again";
		assert(pass(fs));
		assert(isLink(bundle) && found() == "again");
		assert(read(placed + "/Contents/MacOS/exec") == "again");
		assert(fs.noted(kRgfxNotePlaced) && absent(stage));
	}

	// An upgrade from the earlier build's place, the bundle current: the pass moves the tree
	// back, removes the old place, and places the tree in this build's place, linked; the next
	// pass only tags the link.
	reset();
	oldPlacedSystem("old");
	{
		PosixPlace fs;
		currentPass(fs);
		assert(fs.noted(kRgfxNoteOldPlaceLeft) && fs.noted(kRgfxNotePlaced));
		assert(isLink(bundle) && found() == "old" && read(placed + "/Contents/MacOS/exec") == "old");
		assert(absent(oldPlaceDir));
		PosixPlace again;
		currentPass(again);
		assert(again.noted(kRgfxNoteLinkInPlace) && !again.noted(kRgfxNoteOldPlaceLeft));
		assert(isLink(bundle) && found() == "old" && absent(oldPlaceDir));
	}

	// An upgrade from the earlier build's place with a new bundle: the same, the new tree placed.
	reset();
	oldPlacedSystem("old");
	{
		PosixPlace fs;
		assert(pass(fs));
		assert(fs.noted(kRgfxNoteOldPlaceLeft) && fs.noted(kRgfxNotePlaced));
		assert(isLink(bundle) && found() == "new" && read(placed + "/Contents/MacOS/exec") == "new");
		assert(absent(oldPlaceDir) && absent(stage));
	}

	// The old place's tree cannot move back: the link to it and the old place stay, and Metal
	// still finds it; the next pass that can move it does.
	reset();
	oldPlacedSystem("old");
	{
		PosixPlace fs;
		fs.failOldMoveBack = true;
		currentPass(fs);
		assert(fs.noted(kRgfxNoteOldPlaceStays) && fs.noted(kRgfxNoteLinkInPlace));
		assert(isLink(bundle) && found() == "old" && read(oldPlaced + "/Contents/MacOS/exec") == "old");
		assert(absent(placeDir));
		PosixPlace again;
		currentPass(again);
		assert(again.noted(kRgfxNoteOldPlaceLeft) && isLink(bundle) && found() == "old");
		assert(absent(oldPlaceDir) && read(placed + "/Contents/MacOS/exec") == "old");
	}

	// A tree left in the old place beside a system placed in this build's place: the old place
	// goes, and the link and the placed tree stay.
	reset();
	placedSystem("new");
	mkdir(oldPlaceDir.c_str(), 0755);
	{
		PosixPlace left;
		left.version = "left";
		assert(left.stage(oldPlaced.c_str()));
		PosixPlace fs;
		currentPass(fs);
		assert(fs.noted(kRgfxNoteOldPlaceLeft) && fs.noted(kRgfxNoteLinkInPlace));
		assert(isLink(bundle) && found() == "new" && absent(oldPlaceDir));
	}

	// Both places hold a tree and the link names the old one (this build, an earlier one, then
	// this one again): the old place goes, so the link dangles, and the install the missing
	// executable asks for moves this build's tree back, swaps the new one in and places it.
	reset();
	placedSystem("mid");
	assert(::unlink(bundle.c_str()) == 0);
	mkdir(oldPlaceDir.c_str(), 0755);
	{
		PosixPlace left;
		left.version = "old";
		assert(left.stage(oldPlaced.c_str()));
		assert(::symlink(oldPlaced.c_str(), bundle.c_str()) == 0 && found() == "old");
		PosixPlace fs;
		assert(pass(fs));
		assert(fs.noted(kRgfxNoteOldPlaceLeft) && fs.noted(kRgfxNoteTreeBack));
		assert(isLink(bundle) && found() == "new" && absent(oldPlaceDir) && absent(stage));
	}

	// The old place on a read-only volume: nothing changes there, and Metal finds the tree
	// through the link as before.
	reset();
	oldPlacedSystem("old");
	{
		PosixPlace fs;
		fs.readOnly = scratch + "/sys/Caches";
		currentPass(fs);
		assert(!fs.noted(kRgfxNoteOldPlaceLeft) && fs.noted(kRgfxNoteLinkInPlace));
		assert(isLink(bundle) && found() == "old" && read(oldPlaced + "/Contents/MacOS/exec") == "old");
	}

	// A failed swap on a placed system: the same.
	reset();
	placedSystem("old");
	{
		PosixPlace fs;
		fs.failSwap = true;
		assert(!pass(fs));
		assert(found() == "old" && isLink(bundle) && absent(stage));
	}

	// A link that cannot be removed: nothing is staged and the placement stays as it was.
	reset();
	placedSystem("old");
	{
		PosixPlace fs;
		fs.failUnlink = true;
		assert(!pass(fs));
		assert(fs.noted(kRgfxNoteLinkStays) && !fs.noted(kRgfxNoteTreeBack));
		assert(found() == "old" && isLink(bundle) && absent(stage));
	}

	// A placed tree that cannot move back: the link is made again and nothing is staged.
	reset();
	placedSystem("old");
	{
		PosixPlace fs;
		fs.failMoveBack = true;
		assert(!pass(fs));
		assert(fs.noted(kRgfxNoteTreeNotBack));
		assert(found() == "old" && isLink(bundle) && absent(stage));
	}

	// A link that cannot be made: the tree moves back to the bundle's path, whole.
	reset();
	{
		PosixPlace fs;
		fs.failSymlink = true;
		assert(pass(fs));
		assert(fs.noted(kRgfxNoteLinkFailed));
		assert(!isLink(bundle) && found() == "new" && absent(placed));
	}

	// A pass that ended between the placement's move and its link: nothing at the bundle's path,
	// the tree in its place. A placement alone leaves that tree; the next install moves it back,
	// swaps the new tree in, and places that.
	reset();
	placedSystem("old");
	assert(::unlink(bundle.c_str()) == 0);
	{
		PosixPlace fs;
		rgfx_place(fs, placeDir.c_str(), bundle.c_str(), placed.c_str());
		assert(fs.noted(kRgfxNoteNothingToPlace) && read(placed + "/Contents/MacOS/exec") == "old");
		assert(pass(fs));
		assert(fs.noted(kRgfxNoteTreeBack) && isLink(bundle) && found() == "new");
	}

	// A pass that ended with a staged tree left: the next install clears it first.
	reset();
	placedSystem("old");
	{
		PosixPlace left;
		left.failStage = true;
		left.version = "partial";
		assert(!left.stage(stage.c_str()));
		PosixPlace fs;
		assert(pass(fs));
		assert(found() == "new" && absent(stage));
	}

	// A system never placed (a tree at the bundle's path): the update swaps it as before, then
	// places the new tree.
	reset();
	{
		PosixPlace fs;
		fs.version = "old";
		assert(rgfx_install(fs, container.c_str(), bundle.c_str(), stage.c_str(), placed.c_str()));
		assert(!isLink(bundle) && found() == "old");
		PosixPlace up;
		assert(pass(up));
		assert(isLink(bundle) && found() == "new" && absent(stage));
	}

	// The place on a read-only volume (its path not firmlinked to the Data volume): nothing is
	// written there, and the tree stays at the bundle's path, whole.
	reset();
	{
		PosixPlace fs;
		fs.readOnly = scratch + "/sys/System";
		assert(pass(fs));
		assert(fs.noted(kRgfxNotePlaceReadOnly) && !fs.noted(kRgfxNotePlaced));
		assert(!isLink(bundle) && found() == "new" && absent(placeDir) && absent(stage));
		// The next pass, the bundle current, still writes nothing there.
		PosixPlace again;
		again.readOnly = fs.readOnly;
		rgfx_place(again, placeDir.c_str(), bundle.c_str(), placed.c_str());
		assert(again.noted(kRgfxNotePlaceReadOnly) && !isLink(bundle) && absent(placeDir));
	}

	// A placed tree whose volume answers read-only: it does not move back, the link stays, and
	// nothing is staged; the old bundle stays where Metal looks.
	reset();
	placedSystem("old");
	{
		PosixPlace fs;
		fs.readOnly = scratch + "/sys/System";
		assert(!pass(fs));
		assert(fs.noted(kRgfxNotePlacedReadOnly) && !fs.noted(kRgfxNoteTreeBack));
		assert(found() == "old" && isLink(bundle) && read(placed + "/Contents/MacOS/exec") == "old");
		assert(absent(stage));
	}

	char p[1024];
	snprintf(p, sizeof(p), "%s", scratch.c_str());
	TreeFs fs;
	assert(rgfx_tree_remove(fs, p, sizeof(p)));
	printf("place_test: all checks passed\n");
	return 0;
}
