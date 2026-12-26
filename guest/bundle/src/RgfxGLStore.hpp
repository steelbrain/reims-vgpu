/*
 * RgfxGLStore: the GL shader variants the bundle lowered (RgfxGLLowering.hpp), kept on disk
 * across an app's runs, as Metal's compiler service keeps what it compiled for an app in the
 * app's own cache directory.
 *
 * Metal's devices lower a GL variant in their compiler service and keep the result; the device
 * lowers it here, in the app's process (RgfxLowerGLIR), and without a store each run of an app
 * lowered every variant again on the app's thread (measured: Heaven on macOS 26.7.2, an RTX 3090,
 * lowers 411 variants a run, 2 ms at the median, 16 ms at the 90th percentile and up to 37 ms,
 * 2.1 s in all, each run the same). An entry holds only what the lowering answered before, under
 * the identity of everything the lowering reads (RgfxGLVariantKey), so it changes no byte the
 * guest reads, only how soon the guest has it.
 *
 * An entry is a file of its own, named for the SHA-256 of its key: "RGFXGLS1", the key's and
 * the value's u64 lengths, the key, the value, and the SHA-256 of everything before it. A read
 * takes an entry only where it reads whole, its hash is the bytes' and its key is the one asked
 * for; any other entry is removed and the variant lowered again. A write goes to a file of its
 * own and is renamed into place (RgfxWriteFileWhole), so no process reads half an entry.
 * RgfxGLLowerKept queues its writes on the store's own serial queue (putLater), so the app's
 * thread does not wait on an entry's hash, its write or a trim (measured: Heaven on macOS 26.7.2,
 * an RTX 3090, spent 39 ms of its main thread's time at one scene change of its first run in the
 * store's writes). A write the process ends before is lost alone: every entry is a file of its
 * own, renamed into place whole, and a write's own file left behind goes at a later trim.
 * The queued writes hold at most the cap's bytes; a write past them is dropped, and its variant
 * lowered again in a later run.
 * The entries' bytes are capped: past the cap the least recently used are dropped, oldest first,
 * until three quarters of it are left; a read marks its entry used.
 * A read that finds its entry waits for nothing else: the mark is a write to the entry's file, so
 * it is queued behind the entries' writes, and only where the entry's time is not of the last hour
 * (measured: one such write, on the app's thread, held a game's frame for 3.5 s in its close).
 * Removing an entry that does not read whole is queued too. At most kQueuedMarks of
 * these wait at once and one past them is dropped, as are those a process ends before: the entry
 * then keeps its old time, or is removed at a later read.
 *
 * No thread of the app's reads the directory or a file: an open may take seconds, that of a file
 * that is not there too (measured: macOS 26.7.2, a game's first run after a boot stood still for
 * 0.3 to 4 s in opens of entries the directory did not have; what they waited for is not known, and
 * the host's disk was idle in the one looked at). So the store lists its names once, as it is made, on a
 * serial queue of its own (the reads'). A key whose name is not among them is a miss at once; what
 * this process keeps later is added to them, and what another process keeps later is missed, which
 * costs a lowering. An entry that is there is read on that queue, and the caller waits for it for
 * `readWait` at most: past that it lowers the variant itself. The bundle waits 2 ms, the median
 * lowering; a read takes 0.24 ms at the median (both measured on macOS 26.7.2). While a read some
 * caller gave up is still not done, none waits at all. After the names the queue reads each entry
 * once and lets its bytes go, one file at a time behind the callers' reads, so an entry asked for
 * later is in the system's file cache. Where the directory's names may not be read, each entry is
 * asked for by its name, in the same way.
 *
 * Every failure (no directory, a refused read or write, an entry that does not read whole) leaves
 * the variant to the lowering, as without a store; the store says the first one once
 * (takeFirstFailure), and the caller logs it. A read or write the system refuses turns the store
 * off for the process, so a sandbox that refuses its directory reports one refusal, not one a
 * variant.
 *
 * Its files go through the bundle's own file calls (RgfxFiles.hpp), as the bundle's other writes
 * do, never through Foundation's: an app's sandbox may kill the process at a system call it does
 * not list, and Foundation's atomic write makes one that WebKit's WebContent profile on macOS 11
 * leaves out (tests/files_tests.mm, tests/bundle_files_check.sh).
 */
#ifndef RGFX_GL_STORE_HPP_
#define RGFX_GL_STORE_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "RgfxGLLowering.hpp"

/// The key of a variant (newFunctionWithPluginData:bitcodeType:): `identity`
/// (RgfxGLLoweringIdentity: the lowering's sources, the system's generator and LLVM, the OS build,
/// the generator's builtins and environment), the GL IR's `irLength` bytes at `ir` (after its
/// length word), the plugin data's `pluginLength` bytes at `plugin`, the bitcode type and the
/// function's MTLFunctionType. Each field is its tag, its u64 length and its bytes, so no two
/// lists of fields make one key.
std::string RgfxGLVariantKey(const std::string &identity, const uint8_t *ir, size_t irLength, const uint8_t *plugin,
                             size_t pluginLength, uint8_t bitcodeType, uint64_t functionType);

/// The key of a kernel of a variant's module under a stage input descriptor
/// (RgfxGLSpecializeStageIn): the variant's key and the descriptor's (RgfxGLStageIn::key).
std::string RgfxGLStageInKey(const std::string &variantKey, const std::string &stageInKey);

/// The key of a variant lowered to agree with a pipeline (RgfxGLLinkText): the variant's key and
/// what is asked of it (RgfxGLLink::key).
std::string RgfxGLLinkKey(const std::string &variantKey, const std::string &linkKey);

/// A lowered variant as an entry's value: "RGFXGLV1", its stage, and its metallib, entry, return
/// data and stage input text, each after its u64 length. A later bundle reads what an earlier one
/// wrote, so a change of these bytes takes another tag, as a change of an entry's does.
std::vector<uint8_t> RgfxGLEncodeLowered(const RgfxGLLowered &lowered);

/// The variant `value` holds, in `out`; false where it is not one RgfxGLEncodeLowered wrote.
bool RgfxGLDecodeLowered(const uint8_t *value, size_t length, RgfxGLLowered &out);

class RgfxGLStore {
public:
	/// get() waits for its entry however long that takes.
	static constexpr uint64_t kWaitForRead = UINT64_MAX;

	/// A store in `directory`, made with its parents at the first write, of at most `capBytes`
	/// bytes of entries, for lowerings of `identity` (RgfxGLLoweringIdentity), whose get() waits
	/// for an entry's read for `readWait` nanoseconds at most. Lists the directory's names on the
	/// reads' queue.
	RgfxGLStore(std::string directory, uint64_t capBytes, std::string identity = std::string(),
	            uint64_t readWait = kWaitForRead);

	/// Waits for what is queued.
	~RgfxGLStore();

	/// The marks and removals get() queues that may wait at once.
	static constexpr size_t kQueuedMarks = 1024;

	/// The value kept under `key`, in `value`, and marks the entry used. False where there is
	/// none, or where the entry does not read whole, with its hash and the key asked for (the
	/// entry is then removed), and false where its read is not done in the store's `readWait`. It
	/// waits for the entry's read alone: the mark and the removal are made later, on the store's
	/// queue. `*unread` (where given) says whether an entry of the name is there and was not read in
	/// time, so there is nothing to keep.
	bool get(const std::string &key, std::vector<uint8_t> &value, bool *unread = nullptr);

	/// Keeps `value` under `key`, in place of any entry there, and drops the least recently used
	/// entries while they hold more than the cap. False where it was not kept.
	bool put(const std::string &key, const std::vector<uint8_t> &value);

	/// Keeps `value` under `key` as put() does, later, on the store's own serial queue: the caller
	/// does not wait for the write. Dropped where the writes queued would hold more than the cap's
	/// bytes, and where the store is off.
	void putLater(std::string key, std::vector<uint8_t> value);

	/// Waits until what get() and putLater queued before it is done.
	void drain();

	/// For tests: holds what is queued, none starting until it is called with false, as in a
	/// process that ends with writes queued. drain() waits for none while they are held.
	void holdWrites(bool held);

	/// True, with the first failure in `why`, the first time it is called after a failure; false
	/// before and after. A missing entry is no failure.
	bool takeFirstFailure(std::string &why);

	/// Records a failure the caller saw (an entry whose value did not decode).
	void fail(const std::string &why);

	/// Records a failure of the system's (a refused read or write), and turns the store off: its
	/// reads find nothing and its writes keep nothing from then on.
	void refuse(const std::string &why);

	/// The file an entry under `key` lives in.
	std::string pathOf(const std::string &key) const;

	const std::string &directory() const { return directory_; }
	const std::string &identity() const { return identity_; }

private:
	struct Writes; // the queue get()'s marks and removals and putLater's writes go to (RgfxGLStore.mm)
	struct Reads;  // the names, and the queue they and the entries are read on (RgfxGLStore.mm)

	/// Queues marking the entry's file at `path` used, or with `remove` removing it.
	void markLater(const std::string &path, bool remove);

	void trim(); // without lock_ held: it lists the directory and removes files
	bool off();

	const std::string directory_;
	const uint64_t cap_;
	const std::string identity_;
	const uint64_t readWait_;
	std::unique_ptr<Writes> writes_;
	const std::shared_ptr<Reads> reads_; // its queue's too, whose reads outlive a caller's wait
	std::atomic<uint64_t> queued_{0}; // the bytes of the writes queued and not done
	std::atomic<size_t> marks_{0};    // the marks and removals queued and not done
	std::atomic<bool> off_{false};    // refused: nothing is read or written; read without lock_, so
	                                  // a read waits on no write's trim
	std::mutex lock_;                 // guards everything below
	bool made_ = false;               // the directory is there
	bool counted_ = false;     // bytes_ counts the entries in the directory
	uint64_t bytes_ = 0;       // the entries' bytes, as last counted and written since
	std::string failure_;      // the first failure
	bool failureTaken_ = false;
};

/// The variants a process lowered or read from its store, by key, so that a variant the process
/// asks for again is answered from memory, the bytes it answered before: a GL app asks for some
/// variants more than once a run (measured: Heaven on macOS 26.7.2, an RTX 3090, asks for 75 of
/// its 298 variants again, 113 lowerings, 490 ms of its 2.1 s of lowering; and for 8 of its 34
/// stage-in kernels, 10 lowerings). Holds at most `capBytes` of keys and values; past it the
/// oldest go first.
class RgfxGLMemo {
public:
	explicit RgfxGLMemo(uint64_t capBytes);

	/// The variant kept under `key`, in `out`; false where there is none.
	bool get(const std::string &key, RgfxGLLowered &out);

	/// Keeps `lowered` under `key`, where no variant is kept under it already.
	void put(const std::string &key, const RgfxGLLowered &lowered);

	uint64_t bytes();

private:
	const uint64_t cap_;
	std::mutex lock_; // guards everything below
	std::unordered_map<std::string, RgfxGLLowered> entries_;
	std::deque<const std::string *> order_; // entries_' keys, oldest first
	uint64_t bytes_ = 0;
};

/// The variant under `key`: the memo's, where `memo` holds one; else the store's, where `store`
/// holds one that reads and decodes whole; else what `lower` makes, which the store then keeps,
/// written on its queue (putLater), but where it has the entry and did not read it in time.
/// The memo keeps what the store or `lower` gave. `*hit` (where given) says whether `lower` was
/// spared. False, with `why`, where `lower` fails. A null `store` or `memo` is not asked.
bool RgfxGLLowerKept(RgfxGLStore *store, const std::string &key,
                     const std::function<bool(RgfxGLLowered &, std::string &)> &lower, RgfxGLLowered &out,
                     std::string &why, bool *hit = nullptr, RgfxGLMemo *memo = nullptr);

#endif // RGFX_GL_STORE_HPP_
