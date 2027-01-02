//! A command buffer committed in parts as it is walked, so the GPU starts on its first encoders
//! while the host walks the rest (docs/graphics-kext/design.md, "A command buffer in parts").
//!
//! Where the platform starts a command buffer's GPU work only at its commit (the Vulkan
//! platform's runtime records it and submits it then), a long buffer's walk and its GPU work run
//! in series: WindowServer's composite of a Liquid Glass desktop took a walk of 2.6 to 3.5 ms and
//! then 1.6 to 3.3 ms of GPU work a frame on an RTX 5080 Laptop GPU (measured),
//! against a refresh of 8.33 ms. So at an encoder's end, once the part walked so far took
//! [`SPLIT_AFTER`], the walk hands the platform that part (`CommandBuffer::split`), which commits
//! it on the buffer's queue and answers a command buffer of the queue that goes on from it, and
//! the walk goes on in that one. The platform keeps a buffer whole where it cannot make the
//! next part.
//!
//! **Where a part is cut.** At an encoder's end that another encoder follows, by a cut as by a
//! deal ("Two threads at once"), and by a cut inside a long render pass ("Inside a render pass").
//! Between encoders a stream holds only framing ops, which put no work on the GPU: an event's
//! signal or wait, and what the walk reads at the take. The bundle puts the buffer's ask for its
//! submission (`SUBMITTED`) last, after its last encoder, on every buffer of a queue that
//! presents, WindowServer's among them. A cut at the last encoder's end so left a last part of
//! those ops alone, with no GPU work and a submission of its own, which a paced walk waited to
//! commit: 3,736 of the 31,222 parts of an Iris Xe desk walk, a third of those of its Safari video
//! step, and 1,676 of the 55,784 of a Radeon 780M's walk with a window drag, every one a split
//! buffer's last part (perfdiff's walks i-C1 and m-C1, jobs 38812 and 38802, read from
//! their traces). The ops after the last encoder go with it into the last part, as in a buffer
//! committed whole, so what they signal still follows its work.
//!
//! **What it gains** (measured on the M3 Max under macOS 27.0.1, the Vulkan platform on
//! MoltenVK, release, by `composite_cost`: a buffer of 60 render passes of 3 blended quads each,
//! frames one at a time, 200 a run, two runs). From the take of a frame's message to its
//! `CB_COMPLETE`, the median fell from 9.5-9.7 ms whole to 6.0 ms in parts over a 3840 x 2400
//! target, every 4th pass reading it; from 8.5-8.8 to 4.7 ms over 1920 x 1200; and from 10.5-10.6
//! to 7.0 ms over 1920 x 1200 with every pass clearing its target and reading it first. More
//! than the walk itself (1.3-1.5 ms) came off: the runtime's own work at a commit, its recording
//! and submission of the buffer's batches, runs beside the walk too. The walk took 1.5% more
//! instructions. Parts walked [`SPLIT_AFTER`] at least were the fastest of 100, 250 and 500 µs in
//! each shape and run: 100 µs cost the walk 5% more instructions and gained nothing, 500 µs left
//! 0.2-0.4 ms on the table.
//!
//! A buffer of compute encoders alone is cut too (`rt_platform/command.rs` of the Vulkan platform,
//! "Parts"). Measured the same way by `dispatch_cost`'s `fluid` shape, a buffer shaped like
//! Geekbench 7's Fluid Simulation's, of 2,600 encoders of one dispatch each, 6 a run, five runs:
//! from the first message's take to its completion, the median fell from 87.0 ms whole to 34.8 ms
//! in parts, and the walk's CPU time a dispatch from 14.7 to 8.8 µs (164.2k to 110.6k
//! instructions): the runtime measured (metal2vulkan c796a88d6a) does more work for an encoder the
//! more encoders its command buffer holds before it, and a part holds fewer.
//!
//! **How many parts.** A part is cut each [`SPLIT_AFTER`] while nothing the buffer's queue
//! committed, its earlier parts and buffers, is incomplete (`QueueCounts::out`, counted from each
//! commit to its completion's handler), up to its queue's room for command buffers
//! (`TAKE_IN_FLIGHT_MAX`, [`super::cmdbuf`]). Behind such work a part is cut once its estimated
//! GPU time reaches [`PART_GPU`] ([`Pace::cuts`], "What a part's GPU time is estimated from"); with
//! nothing to estimate it from yet, each [`SPLIT_AFTER`]; and never where the buffer's parts had no
//! GPU times. Its walk is cut at [`PART_WALK_MOST`] whatever the estimate. A buffer
//! dealt to two threads behind such work is dealt in two chunks, one a thread ("Two threads at
//! once", below).
//! Each part is a submission to the driver and a job of its scheduler, and a part committed
//! behind work only adds one where the GPU keeps up with the walk: the GPU starts it no earlier
//! than the work before it ends. On an
//! RX 7900 XTX, where a job waits 0.12 to 0.19 ms from its submission to its start on the GPU
//! (amdgpu's scheduler, measured by metal2vulkan's jobstart lane), Geekbench 7's Metal pass took 1,437 parts
//! for Particle Physics' 111 command buffers of its own and 2,631 for Fluid Simulation's 882,
//! 1,256 and 1,703 of their cuts made while an earlier part was not yet seen complete, where
//! Geekbench's own Vulkan pass on the host ran 111 and 882 jobs (perfscout9's gb-xtx-2 and its
//! native run, measured). On an Iris Xe,
//! WindowServer's frames of an animating page took 8.96 parts a command buffer, 22,155 of
//! 25,856 cuts behind incomplete work, 847 of its 2,394 dealt walks begun behind it (lane joins'
//! ja-dev, measured). On an M3 Max, over KosmicKrisp, a part more costs 50 to 75 µs of GPU time,
//! and two or three parts beat nine: a frame of 60 passes took the GPU 0.34 to 0.47 ms longer in
//! nine parts, and was done 0.5 to 1.4 ms later (`composite_cost`, measured). So a part behind
//! work is cut only where its GPU time is long: where the GPU
//! is far slower than the walk, a walk that cut nothing behind its first part went on into parts
//! of several hundred milliseconds of GPU time. On the UHD Graphics 630 of a Mac mini 2018 host
//! (Windows, macOS 26.7.2 guest), an ML burst's command buffer of 794 dispatches in 582 compute
//! encoders went to the GPU in three parts of 22.3, 855.1 and 923.8 ms, one of 541 dispatches in
//! parts of 0.2, 66.2 and 507.3 ms, and the compositor's buffers committed behind them waited 442
//! to 523 ms to start, the desktop's frames 550 ms apart (job 38035, read by lane splitcut).
//!
//! **What a part's GPU time is estimated from.** A part that holds render or video work, by its
//! walk: times the rate of GPU time to walk time that the buffer's parts seen complete measured,
//! else its queue's last walk in parts ([`QueueRate`]). A part of dispatches, with or without
//! blits, by the threads they start ([`Work`]), times the GPU time a thread that the last such
//! parts of the device took, whatever queue or process they were of ([`ThreadRate`]): from each
//! part's start on the GPU to its end there, so no wait before it counts. A dispatch
//! whose ops say no thread count, an indirect one or an indirect command buffer's, leaves its part
//! to its walk.
//!
//! The walk of a dispatch says nothing of its GPU time. macOS's image analysis, some 30 s after a
//! start, commits a buffer of 794 dispatches in 582 encoders. On a UHD Graphics 630, consecutive
//! parts of it took 0.4 to 102 times their walk: a first part of 0.1 ms had the next one walked for
//! 2 ms, which ran for 526 ms, and WindowServer's buffers waited 0.85 to 1.4 s behind the buffer
//! (measured). By their threads, the same parts lie within about six times of one another. Single
//! kernels lie further apart: with each encoder a part of its own, an Iris Xe took 0.2 to 0.4 ns a
//! thread for most and 16 to 40 for the one that took most of the time (measured). So a part may
//! still run several times its estimate, and the walk waits by its parts' age too. In one boot each
//! on the UHD Graphics 630, a buffer behind the analysis' three long ones waited 386 ms at the most
//! by the walk alone and 259 by the threads (measured); one encoder of a million threads takes
//! some 180 ms there, which no cut divides.
//!
//! **Long buffers.** One kernel of few threads can take most of a buffer's GPU time, which the rate
//! over all kernels does not see coming: a part of 28 encoders of the analysis' third buffer took
//! 624 ns a thread and 222 ms, where none before it took over 135 ns (measured on the UHD Graphics
//! 630). In another boot there an app's window waited 310 ms for its frame (measured), at the time
//! of that buffer. So once a part of dispatches ran for [`PART_LONG`] on the GPU, the rest of its
//! buffer is cut after [`LONG_ENCODERS`] encoders too, where the buffer's own mean GPU time an
//! encoder, its longest part aside, makes them [`LONG_PART_GPU`], and its walk waits while two of
//! its parts are out, whatever the estimate. The longest part says nothing of the others: counted
//! in, a first encoder of some 50 ms had the 2,599 light ones after it cut in 5 or 6 parts more, for
//! 1.3 % of the buffer's time on a Radeon RX 550 (measured). A walk that isn't paced goes on as in any
//! buffer: its short parts would fill its queue, and the rest would go as one. Such a buffer is
//! counted once ([`LONG_BUFFERS`]). Replayed at the times of the parts of two boots on that GPU, each encoder's
//! share of its part's time fitted by its kernels, the longest wait behind the third buffer falls
//! from 271 and 303 ms to 128 and 117, in 102 parts for 40; behind the second it stays that of the
//! encoder no cut divides (calculated).
//!
//! **Direct dispatches by their threads.** A burst of compute is often walked before any of it
//! answers a GPU time, so its first parts alone could keep the GPU for many refreshes. A part that
//! holds direct dispatches, and blits at the most, is therefore cut at an encoder's end once their
//! threads reach a limit too, whatever its queue has out (`early_grid`): [`FIRST_THREADS`] until a
//! part of the buffer is seen complete, and then the threads that ran for [`DISPATCH_SLICE`] at the
//! rate of the last one seen complete, within [`MIN_THREADS`] and [`MAX_THREADS`] and at most
//! double the limit before. A paced walk waits while two or more such parts are out with more
//! threads than one limit. A part without GPU times leaves the rest to the rules above. Such cuts
//! are counted ([`DISPATCH_CUTS`]).
//!
//! Once a buffer of its context waits for the walk's last commit, the walk waits for nothing more,
//! but goes on cutting where the buffer's remaining ops are direct dispatches over bound buffers
//! alone: a part then takes at least its share of the threads left over the places its queue has
//! for command buffers ([`fits_share`]), and each goes to the GPU as a submission of its own
//! (`CommandBuffer::split_for_peer`).
//!
//! **Inside a render pass.** A frame drawn in one long pass has no encoder's end to cut at, so the
//! GPU waited for the walk of the whole pass: of a WebGL page's 30,000 draws a frame, 6.0 ms of a
//! 36 ms frame on a Radeon 780M and 9.1 of 51 ms on an Iris Xe (measured, from the walk's start to
//! the pass's on the GPU). So the walk also cuts an open pass (`CommandBuffer::split_pass`): the
//! pass ends in the part so far, its attachments stored, and goes on in the next part, which loads
//! them, with everything set on its encoder as it was. The walk looks each
//! [`PASS_LOOK_OPS`](super::cmdbuf::PASS_LOOK_OPS) ops of a pass and cuts where all of these hold:
//! - nothing its queue committed is incomplete but one part of the buffer's own at the most
//!   (`work_holds_pass`): behind other work the GPU has work already, and a cut would only add to
//!   it; behind one part the next waits ready for the GPU, which else goes idle from that part's
//!   end until the walk sees its completion and cuts again;
//! - the part was walked [`PASS_CUT_LEAST`] at least, and [`PASS_CUT_TIMES`] times what the cut's
//!   store and load of the attachments, and its resolve of them, cost ([`pass_cut_least`]);
//! - the ops left in the buffer, at the pass's own rate of time to bytes so far ([`walk_left`]),
//!   take the walk as long again, so the GPU has that long to gain;
//! - the queue holds room for another command buffer, the buffer could be committed now
//!   (`GraphicsDecoder::may_commit_now`), and its context's gate is free or its own, as for a cut
//!   at an encoder's end;
//! - the platform cuts the pass (`CommandBuffer::pass_kept_whole`): the Vulkan platform keeps
//!   whole a pass that resolves an attachment as it ends; one with a `Memoryless`
//!   attachment, or an attachment rendered through another image; one that has read an attachment,
//!   or counts its draws' samples now; and one whose command buffer holds a copy of host pages
//!   or was refused memory.
//!
//! **A slow pass.** A pass of few draws that each take the GPU long is walked in microseconds, so
//! none of that cuts it, and an amdgpu host resets the GPU under a job of 2 s. So a pass, and a
//! buffer at an encoder's end, is also cut once the render ops since the last cut are estimated at
//! [`PASS_GPU_MOST`] of GPU time, whatever was walked and whatever its queue has out; the platform,
//! the queue's room, the commit order and the gate still hold it, as above. A paced walk then
//! waits while two parts are out. The estimate is the ops' bytes times the GPU time a byte that the
//! queue's parts of render ops alone took ([`DrawnRate`]): none until one of them ran for a quarter
//! of [`PASS_GPU_MOST`], so a GPU that ends them sooner sees no such cut. Once a queue's render ops
//! are quick again, each part seen complete brings the estimate down, a cut one among them: the
//! needless cuts, each some 0.1 ms, end after a few dozen parts at the most (calculated). Where it
//! says that a few hundred ops take so long, the walk looks at each op. Not cut so are the first
//! slow pass of a queue, which nothing measured before it, one draw however long, a pass the
//! platform keeps whole, a buffer not cut at all ("Which buffers"), and the passes of one dealt to
//! two threads, which a slow queue's is not.
//!
//! A buffer dealt to two threads, and a pass with a slot that holds a refused object, are not cut
//! inside a pass. What the pieces keep of one another is the platform's: its order of the draws,
//! its bindings and state, its fences (a fence the pass updates is updated in the last piece alone,
//! and one it waited for is waited for in each) and its visibility results. Each cut is counted
//! ([`PASS_CUTS`](super::cmdbuf::PASS_CUTS)), and each pass a cut was due in and not made, once,
//! by its reason (`pass-cut-kept-*`).
//!
//! **How far ahead of the GPU.** Every command queue of the guest's may share one `VkQueue`
//! (RADV's single graphics queue, any device with fewer queues than the guest's), whose work runs
//! in its submission order, and the runtime submits each
//! command buffer's batches as they are ready, at its commit. So a buffer of another queue,
//! WindowServer's among them, committed after a walk's parts runs after all of them: in the burst
//! above, the walk committed its parts within 39 ms, and the probe's buffers committed 1.3 s
//! later still waited 460 ms for the last. Cutting smaller parts alone would not have helped
//! them. A walk on its queue's lane therefore waits, after a cut, while two or more of its parts
//! are out and their estimated GPU time is over [`PACE_AHEAD`] ([`Pace::waits`]; with
//! nothing to estimate it from yet, while their walk is over [`PACE_UNKNOWN_WALK`]), or the
//! oldest of them was committed [`PACE_AHEAD`] ago or more, and goes on as its parts are seen
//! complete. The oldest's age is what the GPU itself shows: an estimate from the parts seen
//! complete is blind while none completes, as the GPU runs a part far longer than it estimated.
//! In the burst above, a buffer of 541 dispatches walked parts that its first four, of 0.0 to 0.6
//! times their walk, estimated at 0.6 ms each, and that took 164, 23, 55, 38 and up to 120 ms,
//! none seen complete as its 22 parts were committed within 44 ms (lane splitcut, job 38627).
//! One part out never holds the walk, so the GPU runs a part while the walk walks the next, and
//! a buffer of another queue committed meanwhile waits for about two of the walk's parts at most
//! ([`PART_GPU`]), or for an encoder longer than that, which no cut divides. Where the GPU keeps
//! up with the walk, its parts complete well within [`PACE_AHEAD`] and nothing waits. The wait is
//! the lane's job's (`Lane::waiting`), so the lane's next buffer walks meanwhile, and only a
//! lane's thread waits: never a queue's service thread or a doorbell's, which walk only short
//! buffers.
//!
//! A walk is never paced once it waited for or signalled an event by an op: a part's completion
//! may then wait for a buffer committed only after the walk's last part, as one whose process
//! signals the event once it sees the walk's buffer scheduled; and a buffer that waits for an
//! event by an op is not cut at all ("Which buffers"). Nor is it paced once a buffer of its
//! context waits for its last commit: a commit at the gate below, a buffer dealt to two threads
//! that is to take the gate, a commit of another of the process's queues that names the walk's
//! queue in the commit order ([`super::commit_order`]), or one that waits for the context's
//! tickets or range messages ([`super::sequencer`]). Such a buffer would wait for a paced walk's
//! end, and a part may wait for it on the GPU: a part's waits from its begin, for a cache's fill
//! (which waits for the buffers begun that use the cache) or for another queue's buffer in the
//! surface order, are for buffers committed or still to be committed, and the walk goes on
//! unpaced once one of those waits for it. A wait ends at once where a reset of the device
//! begins, the buffer's queue ends or a part fails, within a [`WAIT_SLICE`] where such a buffer
//! waits, and once [`PACE_WAIT_MOST`] passes with none of its parts seen complete; the walk then
//! goes on unpaced to its end, cutting and committing its parts as before. A lost device fails
//! its parts, whose completions end the wait. What the guest sees changes only in time: a paced
//! buffer's last part, and so its `CB_SCHEDULED` where it waits for that, comes once the GPU has
//! nearly finished its earlier parts rather than at the walk's speed.
//!
//! Before that rule, a limit on the parts out, under which the walk went on into a longer part
//! while the GPU was behind, gained nothing measured by the decoder alone: `dispatch_cost`
//! (release, the median of 5 runs of 6 repetitions) measured its fluid shape and its heavy one,
//! whose GPU work outlasts its walk as Fluid Simulation's does on a Radeon 780M, with at most 2
//! or 16 parts out against no limit, on metal2vulkan afba68e6e4:
//! - Radeon 780M (RADV): the heavy shape's latency 166.8 and 167.0 ms against 166.2 ms, its walk
//!   6.6 and 7.0 µs a dispatch against 7.3 µs; the fluid shape's GPU keeps up, so neither limit
//!   was reached;
//! - Iris Xe (ANV): heavy 252.4 and 252.2 ms against 253.0 ms; fluid as on the 780M;
//! - M3 Max (MoltenVK): the latency rose from 33.8 to 44.3 and 35.7 ms (fluid) and from 121.9 to
//!   132.2 and 127.2 ms (heavy), the cuts waiting for MoltenVK's late completions. Parts that
//!   double in length (250, 500, 1,000 µs and on) lost there too: 45.6 and 139.2 ms against 34.4
//!   and 122.3 ms.
//!
//! A walk in parts takes no more instructions than a whole one, but it stalls longer. Each
//! part's commit, and its GPU work beside the walk, cost the walk 110 to 210 thousand cycles on
//! the Iris Xe and the Radeon 780M (the fluid shape in 88 and 72 parts, against whole).
//! At metal2vulkan bc12f6d95a a busy GPU stalled the walk far more: on the Radeon 780M the heavy
//! shape's walk took 55.8 thousand cycles a dispatch against fluid's 34.5 thousand, for 55.7 and
//! 59.0 thousand instructions. Fluid Simulation's walk there took 33.6 µs a dispatch in parts
//! against 17.2 µs whole (perfscout5's dp-gbr-780m against perfscout4's gbr-780m). At
//! afba68e6e4 the heavy shape's walk takes 30.2 thousand cycles against fluid's 33.3 thousand.
//!
//! **What stays as it was.** The parts run in their order on the queue, as the encoders of one
//! buffer do, and each part is committed only where the whole buffer could be committed then,
//! waiting for nothing (`GraphicsDecoder::may_commit_now`): its turn on its queue is next, every
//! ticket and range message before its begin is done, and the buffers its `COMMIT_ORDER` names
//! are committed. Every wait of the last commit was met at the first part, so the walk waits
//! between parts for nothing but its own parts' completions where it is paced ("How far ahead of
//! the GPU"). Its handlers, records and tickets are the last part's, and come as they
//! came: its `CB_SUBMITTED`, `CB_SCHEDULED` and `CB_COMPLETE` once each, its ticket given back
//! at the last commit, its commit marks raised there. Its outcome is all the parts' ([`Parts`]):
//! the first failed part's error, else the last part's; and GPU times that start at the first
//! part's start and span the parts' GPU time summed, never ending after the last part's end
//! (below, "Its GPU times"). A signal of a shared event stays in the part it was encoded in, before the
//! cut, and its value goes to the guest as the event reaches it, as a whole buffer's does; one
//! of a shared event whose create the host refused goes with the buffer's completion, after its
//! last part. A buffer whose walk faults after a part has its failure at its stand-in's
//! completion, as any buffer whose walk faults; the parts committed before the fault ran, as the
//! encoders before a fault of Metal's GPU run.
//!
//! **Its GPU times.** Each part runs once the walk has handed it over, so the GPU waits between
//! parts for the walk of the next: from the first part's start to the last part's end the buffer
//! spans the host's walk of it, which a Mac, whose GPU is handed the whole buffer at its commit,
//! never waits for. The guest's compositor reads these times: macOS's SkyLight and QuartzCore,
//! which composite WindowServer's frames, reference `GPUStartTime` and `GPUEndTime` (on
//! macOS 27), and the bundle answers them with the record's span
//! (`rgfxNoteGPUTimes:`). On a Mac one buffer spans its encoders' GPU time summed: on both x86
//! Macs (macOS 26.7.1, an AMD Radeon Pro 5300M and an Intel UHD Graphics 630), a buffer of 8 or
//! 32 compute encoders or render passes spanned what the same encoders committed one buffer each
//! summed (AMD: 32 compute encoders 6.31 ms whole, 7.37 summed; 32 passes 11.04 and 10.89; Intel:
//! 13.05 and 12.41; 59.56 and 59.99), the CPU's time encoding it never counted, and its
//! `GPUStartTime` came 0.08 to 0.40 ms after its commit (measured, `oracle_cmdbuf DEVICE
//! gputimes`; docs/graphics-kext/dgpu-oracle.md, Q7). So the record starts at the first part's
//! start, which the GPU reached soonest after the commit, and spans the parts' GPU time summed,
//! each part's end less its start: the time the buffer's work kept the GPU, as a buffer committed
//! whole answers it. It never ends after the last part's end, where parts that overlap on the GPU
//! sum to more.
//!
//! So the record's end (`gpu_end_ns`) falls before the last part's own end by the GPU's waits
//! between parts, and no guest code reads it as a time: the bundle answers `GPUEndTime` with the
//! guest's own clock as it takes the record, and `GPUStartTime` with the record's end less its
//! start before that, no earlier than the buffer's post (`rgfxNoteGPUTimes:`, held by the bundle's
//! `test_reply_reader_completion`). The guest so sees the parts' GPU time summed as the buffer's
//! run, ending after its last part's end by the record's delivery, as a buffer committed whole
//! does. In steady Launchpad on a Radeon 780M (macOS 26.7.2, metal2vulkan 574223a971, 11-16), 63%
//! of the guest's command buffers, all WindowServer's, were committed in parts (16 at the median,
//! 28 at most). Their gaps came to 2.3 to 2.6 ms at the median, and their records were posted 79
//! to 80 us after the last part's own end at the median and 0.44 to 0.95 ms at the 99th
//! percentile, against 66 to 69 and 115 us for a buffer committed whole (measured, lane splitend's
//! walk sb-base1, job 35830). Of the readers of these times in macOS 27's frameworks
//! (QuartzCore's `CA::OGL::MetalContext` completed handlers, SkyLight's hitch telemetry and debug
//! HUD, RenderBox's frame statistics), none paces frames from them. The
//! handler the merge runs reads the last part's own GPU end ([`last_part_end`]), for the presents'
//! late-show lines (`graphics/present.rs`).
//!
//! **What another message sees** ([`SplitGate`]). While a buffer of a context has parts out, from
//! its first part's commit to its last, no other command buffer of the context is committed, and
//! the context's range messages that come are carried out after its last commit: each other
//! message comes wholly before the buffer's parts or wholly after them, as it would before a
//! whole buffer's commit or after it ("What a walk sees"). A buffer splits only while no other
//! commit or range message of its context is under way; the others' commits wait at their
//! commit, never the walk, and ring 0 never waits.
//!
//! **Which buffers.** One of a context, whose walk is not ordered on its queue (a video buffer's
//! is), that waits for no event and is behind no buffer of its queue that does ([`super::cmdbuf`]'s
//! `Held`), and whose queue holds room for another command buffer, so the platform's make of the
//! next part waits for none. One that uses an IOSurface and waits for a pipeline's compile alone
//! ([`super::tables::QueueCounts::compiles`]) gets its records as late as one that waits for an
//! event, but is cut as any other: the compile ends by the host's work, and its records are its
//! last part's either way. Uncut, a guest's image analysis of 795 dispatches ran 192 ms on an Iris
//! Xe in one submission, every other queue's work behind it (measured).
//!
//! **Two threads at once.** A walk in parts still runs on one thread, and the runtime's lowering
//! is most of it: WindowServer's frame in Launchpad's open view, one command buffer of about 107
//! render passes, took a walk of 14.9 ms at the median, 91% of it in the runtime's calls, so its
//! present was answered two refreshes on (an RTX 3090 host, every driver listed, metal2vulkan
//! pin 92; job 30753, measured). So a buffer that may be cut, of
//! [`DEAL_MIN_BYTES`](super::cmdbuf::DEAL_MIN_BYTES) of ops and
//! [`DEAL_MIN_ENCODERS`](super::cmdbuf::DEAL_MIN_ENCODERS) at least, all of them render and
//! blit encoders that hold no event, rate map, indirect command buffer, residency of resources
//! or synchronize (`cmdbuf.rs`'s `deal`), is cut at encoder ends into chunks of
//! [`DEAL_CHUNK_BYTES`](super::cmdbuf::DEAL_CHUNK_BYTES) of ops or more, the ones after the first
//! longer ("The chunks after the first"), or into two chunks, at the first encoder's end past
//! half its ops, where its walk starts behind work its queue committed and not yet complete ("How
//! many parts"). They are dealt to the lane's thread and a helper thread ([`super::helpers`]),
//! handed over at once as the walk starts: the first chunk to the lane's thread, then the longest
//! first, each to the thread dealt fewer bytes so far (`cmdbuf.rs`'s `helper_chunks`), so the
//! longest starts at once on the thread that is free (chunks of one length go in turn, the odd ones
//! to the helper), and each thread walks its chunks in their order. Each chunk goes into a command
//! buffer of its own on the buffer's queue, which the platform makes before any chunk is walked
//! (`CommandBuffer::part`), each while the queue holds room, as a cut's make does, so no make waits
//! on the queue's room while parts of the buffer wait uncommitted (where the room runs out first,
//! the buffer is walked as a whole is); the first chunk goes into the buffer's own; the helper
//! walks its chunks on a handle whose view of the context's table is a twin of the
//! buffer's (`View::twin`), so it names what the buffer names. After each of its own chunks the
//! lane's thread commits every chunk walked, in their order, each but the last as a part
//! (`CommandBuffer::commit_part`), waiting for the helper only for the chunk it is to commit
//! next, so the GPU runs each part while the rest is walked: a split into two ranges walked at
//! once, the later range's work reaching the GPU only at their join, took the walk's end from
//! 14.8 to 8.2 ms but left the later range's GPU work, 3.7 ms, after it (jobs 31216 against
//! 31226). A part goes where the whole buffer could be committed then, as a cut does; at
//! the walk's end, once every wait of the buffer's commit is met. The last chunk's command buffer
//! is the buffer's last part. The runtime takes command buffers of one queue encoded on several
//! threads at once and committed in order from one (metal2vulkan's answer, 11-14).
//!
//! What stays as it was is what a walk in parts keeps (above): the parts run in their order on
//! the queue, their outcome is all of theirs, the last part carries the buffer's handlers,
//! records and tickets, and the context's gate is held from its first part's commit to its last.
//! No chunk signals or waits for an event, so no value goes to the guest from a helper. None
//! synchronizes a resource: that copies into an IOSurface's pages what the walk saw written before
//! it, which a chunk walked beside those before it has not seen, and its landing goes with the
//! buffer's completion. A walk that faults or stops in a chunk answers as the first such chunk in
//! their order does, as a whole walk that faults there after its parts: the parts committed before
//! it ran, and nothing at or after it is committed. Chunks no helper has started by the end of the
//! lane's first are taken back and walked by the lane's thread into the buffer's current part, as a
//! walk goes on, so a walk never waits for a helper to come free. Each op is walked once, on one
//! thread or the other: what a walk does once a buffer (its names found, its uses of
//! device caches told at the commit, in the chunks' order) is done once. A `cbpar` trace event
//! gives each buffer's chunks and their walks, and a `cbdeal` event each chunk's.
//!
//! More threads than two are not worth it. A short stream of many passes (40 to 68 KiB of ops, 64
//! passes) walked on up to four, only behind work the GPU ran in less than two threads walked it,
//! gave 24 and 27% more frames of 256x256 on an integrated Intel GPU where other work held half
//! the processors, but took 5 to 10% longer between two frames where they were idle, and changed
//! nothing at 1920x1200, where the GPU never waits for the walk (measured).
//!
//! **The chunks after the first.** The first chunk is short, for the GPU to start soon. Each part
//! costs its submission, though, and between two parts the GPU waits for the next one's: a
//! composite of 140 to 200 KiB of ops, WindowServer's over a 5K display in Mission Control, went
//! in 33 parts of 4 KiB, each about 50 us of a thread's walk, and its GPU spent 3.20 ms a frame at
//! the median between parts against 1.63 ms at work; in 8 parts 0.51 ms, and the frame was shown
//! 2.8 ms sooner (measured on RADV by the author of the change that found it). So a chunk after
//! the first is as long as a thread walks in [`SPLIT_AFTER`], by the walk of its queue's last
//! dealt buffer ([`QueueRate::dealt_in`]), as a part cut on one thread is; as short as the first
//! where that thread walks slowly, or before a buffer of the queue was dealt; and no longer than
//! what cuts the rest into [`DEAL_LATER_PARTS`](super::cmdbuf::DEAL_LATER_PARTS), which with the
//! first are as many parts as the runtime takes with none seen complete, so fewer would save no
//! wait for a completion. The lane's thread commits a chunk of the helper's only after its own
//! beside it, so the GPU gets the work after the first chunk later, the longer they are: an
//! RX 7900 XTX, which ran a composite of 60 passes in 1.5 to 1.8 times what it took to walk, was
//! idle by then where the rest went in two or three chunks, and ended it 0.1 to 0.2 ms later than
//! in chunks of 4 KiB; a Radeon 780M ended it as soon with either (`composite_cost`, measured).
//!
//! **The chunks on a Mac.** There a part costs the frame more than elsewhere: the runtime is on
//! Vulkan over Metal, and the two timestamps of a committed command buffer took it 0.09 ms on an
//! M3 Max (metal2vulkan's measure). So the chunks after a buffer's first, which stays short for
//! the GPU to start soon, are as long as a thread walks in [`SPLIT_AFTER`], by the walk of its
//! queue's last dealt buffer ([`QueueRate::dealt_in`]), and no longer than half of what the first
//! leaves, so each thread has one. A composite of 60 passes went in 4 to 5 parts so, where it had
//! gone in 9 of 4 KiB, and ended 0.58 to 0.98 ms sooner in each of 18 rounds, at 3840x2400,
//! 1920x1200 and 960x600: 0.13 to 0.2 ms a part, the two timestamps among them (an M3 Max,
//! `composite_cost`, measured). A walk that macOS runs on an efficiency core walks less in that
//! time, and more parts would make its frame later still: so no chunk is shorter than a third of
//! what the first leaves, or, in a longer buffer, whose GPU work a longer chunk would hold up,
//! than [`DEAL_LATER_BYTES`](super::cmdbuf::DEAL_LATER_BYTES).

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_graphics::ops::compute::{
    RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, RGFX_OP_COMPUTE_DISPATCH_THREADS,
    RgfxComputeOpDispatchThreadgroups, RgfxComputeOpDispatchThreads,
};
use reims_vgpu_vulkan::core::platform::command::{CompletedHandler, CompletedInfo, PassMoved};
use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsErrorText};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex};
use zerocopy::FromBytes as _;

use super::commit_order::WAIT_SLICE;
use super::sequencer::RangeOp;

/// How long a part of a command buffer is walked, at least, before the walk commits it at an
/// encoder's end: each part costs its commit and the next part's make on the walk's thread, and
/// the GPU's wait for the part before it at their boundary. The fastest of those measured (the
/// module docs, "What it gains").
pub(crate) const SPLIT_AFTER: Duration = Duration::from_micros(250);

/// The least a part is walked before the walk cuts it inside a render pass, and the least of the
/// buffer left to walk then ("Inside a render pass"): on a Radeon 780M, the walk's commit of the
/// part and its make of the next are 2% of it. It covers what a cut costs the GPU whatever the
/// attachments' size: 0.01 to 0.05 ms in most passes on an RTX 2080, an RX 550, an RX 7900 XTX and
/// that 780M, and up to 0.15 ms in one of blended draws at 2880 x 2880 on the RX 550. On an M3 Max,
/// whose GPU renders in tiles, it is 0.2 to 0.6 ms, and a pass walked in 2 ms finished sooner all
/// the same, cut in two, four or eight (measured by `draw_cost`'s `fish_cost`).
pub(crate) const PASS_CUT_LEAST: Duration = Duration::from_micros(500);

/// How many times a cut's own cost ([`PASS_CUT_NS_A_MIB`]) that least is, at the least. A cut
/// gains what the GPU would have waited, up to the walk left, and where the GPU would not have
/// waited it loses its cost.
const PASS_CUT_TIMES: u64 = 4;

/// What a cut of a render pass costs the GPU, in nanoseconds a MiB of the pass's attachments,
/// which the earlier part stores and the later one loads. The 253 MiB of a colour and a depth
/// attachment of four samples at 2880 x 2880 took 0.01 to 0.02 ms on an RX 7900 XTX, 0.04 to
/// 0.11 ms on an RX 550, and on an M3 Max no more than 16 MiB took there (measured by
/// `draw_cost`'s `fish_cost`): the slowest's, rounded up. No Apple GPU of less memory bandwidth
/// is measured.
const PASS_CUT_NS_A_MIB: u64 = 500;

/// What a resolve costs the GPU, in nanoseconds a MiB of the samples it reads and the texels it
/// writes: 7,000 to 11,000 on a Radeon 780M and an RX 550, a tenth of that on an RX 7900 XTX
/// (measured by `draw_cost`'s `fish_cost`, a colour and a depth attachment of four samples at
/// 1024 x 1024 to 2880 x 2880).
const PASS_RESOLVE_NS_A_MIB: u64 = 11_000;

/// The least walked, and left to walk, for a cut inside a render pass that has the GPU move
/// `moved` ("Inside a render pass"): [`PASS_CUT_LEAST`], or [`PASS_CUT_TIMES`] the cut's cost.
pub(crate) fn pass_cut_least(moved: PassMoved) -> Duration {
    let cost = |bytes: u64, ns_a_mib| bytes.saturating_mul(ns_a_mib) >> 20;
    let cost = (cost(moved.attachments, PASS_CUT_NS_A_MIB))
        .saturating_add(cost(moved.resolves, PASS_RESOLVE_NS_A_MIB));
    PASS_CUT_LEAST.max(Duration::from_nanos(cost.saturating_mul(PASS_CUT_TIMES)))
}

/// How long the walk of the `left` bytes of ops left takes, at the rate of the `walked` bytes that
/// took it `spent`; none where it walked none.
pub(crate) fn walk_left(spent: Duration, walked: usize, left: usize) -> Duration {
    let Some(times) = (left as u128).checked_div(walked as u128) else {
        return Duration::ZERO;
    };
    let rest = (left as u128 % walked as u128) * spent.as_nanos() / walked as u128;
    let nanos = (times.saturating_mul(spent.as_nanos())).saturating_add(rest);
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

/// The GPU time, as estimated ([`Estimate`]), a part cut behind its queue's incomplete work is
/// walked to ("How many parts"): a refresh at 60 Hz, as [`PACE_AHEAD`], so a buffer of another
/// queue committed behind a paced walk's parts waits for about two of them at most. Each part
/// costs its boundary: on a Radeon 780M (RADV), `dispatch_cost`'s heavy shape cut behind work at
/// 4 ms took 51.0 parts a command buffer against 3.0, and 186.4 ms against 181.8 ms, and at
/// 16 ms 14.3 parts and 183.5 ms against 181.5 ms (lane splitcut, jobs 38121 and
/// 38356); Geekbench 7's Fluid Simulation took 2% more GPU time at 4 ms (jobs 38192
/// against 38191); an Iris Xe and the M3 Max lost nothing. A boundary's own GPU cost there
/// is smaller, a full barrier at the part's end and two timestamps, about 34 µs of span at the
/// median (metal2vulkan's fills of 64 MiB in 3 or 51 parts, job 38426); the rest is not
/// measured, the overlap of independent dispatches lost across a cut its expected cause. Chosen
/// from those.
pub(crate) const PART_GPU: Duration = Duration::from_millis(16);

/// The longest a part cut behind its queue's incomplete work is walked, whatever its estimated
/// GPU time ("How many parts"): on the UHD Graphics 630, a rate of GPU time to walk time of 100
/// makes it 200 ms of GPU time, as long as one of its longest compute encoders; on a Radeon 780M,
/// `dispatch_cost`'s heavy shape reaches [`PART_GPU`] in less. Chosen, not measured.
pub(crate) const PART_WALK_MOST: Duration = Duration::from_millis(2);

/// The GPU time, as estimated, at which a part's render ops are cut whatever their walk and their
/// queue's other work ("A slow pass"): a quarter of the 2 s after which Linux's amdgpu, and Windows
/// by default, reset the GPU under a job, as an estimate can be several times too low. Chosen, not
/// measured.
pub(crate) const PASS_GPU_MOST: Duration = Duration::from_millis(500);

/// The bytes of render ops that the walk looks at one by one where they are estimated at a quarter
/// of [`PASS_GPU_MOST`]: those of [`PASS_LOOK_OPS`](super::cmdbuf::PASS_LOOK_OPS) ops of up to
/// 64 bytes, as binds and draws are.
const LOOK_BYTES: u64 = 16 << 10;

/// The GPU time, as estimated, of a walk's parts committed and not seen complete above which the
/// walk waits before it goes on, and the age of the oldest of them at which it waits whatever
/// the estimate ("How far ahead of the GPU"): a refresh at 60 Hz, which a compositor's buffer
/// committed behind them waits at most besides the part the GPU is running. Chosen, not
/// measured.
pub(crate) const PACE_AHEAD: Duration = Duration::from_millis(16);

/// The GPU time of a part of dispatches from which its buffer is a long one ("Long buffers"):
/// twice what a part is cut at ([`PART_GPU`]). By the replay named there, any from 24 to 40 ms
/// does as well, on that GPU, on one 1.4 times as slow and on one that takes 0.7 of its time; at
/// 48 ms, one boot's buffer has no such part before its longest on the last.
pub(crate) const PART_LONG: Duration = Duration::from_millis(32);

/// The encoders a part of dispatches of a long buffer is cut after ("Long buffers"), where they are
/// [`LONG_PART_GPU`] by the buffer's own mean. By the replay named there, a buffer of another queue
/// waits as long with 8 as with 12, within 16 ms, and up to 219 ms longer with 16.
pub(crate) const LONG_ENCODERS: u32 = 12;

/// The least GPU time such a part is cut at, half of [`PART_GPU`], each encoder counted for the mean
/// of those of the buffer's parts of dispatches seen complete, the longest aside: a part costs its
/// boundary, some 0.1 ms on a Radeon 780M ([`PART_GPU`]), and a buffer of many short encoders after
/// a long one would be cut in one for each 12 of them.
pub(crate) const LONG_PART_GPU: Duration = Duration::from_millis(8);

/// The count of the long buffers ("Long buffers"), each once.
pub(crate) const LONG_BUFFERS: &str = "long-buffers";

/// The threads of direct dispatches a buffer's first part is cut at ("Direct dispatches by their
/// threads"), before one of its parts is seen complete, whatever its queue has out. Chosen, not
/// measured.
const FIRST_THREADS: u64 = 1 << 24;
/// The fewest threads a part is cut at by that rule, so that a slow kernel's parts do not each
/// hold next to nothing. Chosen, not measured.
const MIN_THREADS: u64 = FIRST_THREADS / 8;
/// The most, so that a run of cheap dispatches does not hide a slow one. Chosen, not measured.
const MAX_THREADS: u64 = FIRST_THREADS * 16;

/// The GPU time a part of direct dispatches is sized for, by the last one seen complete ("Direct
/// dispatches by their threads"): the shortest of those tried that made a long buffer less than
/// 0.5 % longer, since each part costs its boundary. On an RTX 5080 Laptop GPU, `dispatch_cost`'s
/// heavy shape took 415.0 ms with parts cut by [`PART_GPU`] alone, 422.3 at 750 µs (+1.8 %), 418.0
/// at 1.5 ms, 417.3 at 2 ms, 416.2 at 3 ms (+0.3 %), 415.7 at 4 ms and 415.4 at 6 ms: medians of
/// two rounds of two runs, of seven for the first two sizes, each size's rounds within 0.7 ms.
/// Beside it, another queue filled 1 MiB each 8.33 ms, and 95 % of the fills were done within
/// 32 ms of their begin with [`PART_GPU`] alone, 1.7 at 750 µs, 4.0 at 2 ms, 5.9 at 3 ms, 8.2 at
/// 4 ms and 12.2 at 6 ms. On a Radeon 780M (RADV), 25 to 30 ms, 1.7 to 2.2 at 750 µs, 4.2 to 4.3
/// at 2 ms and 8 to 9 at 4 ms; 3 ms was not tried there, and its rounds lay too far apart, 215 to
/// 255 ms, to show a loss of a few per cent (measured).
const DISPATCH_SLICE: Duration = Duration::from_millis(3);

/// A peer waits for the last host commit, so the walk cannot wait for
/// a slot. Spend a slot only on at least its share of the work left.
/// The command buffer in hand holds the final part, even with no room.
pub(crate) fn fits_share(left: u64, threads: u64, room: usize) -> bool {
    let slots = u64::try_from(room).unwrap_or(u64::MAX).saturating_add(1);
    room != 0 && threads >= left.div_ceil(slots)
}

/// The extra boundaries actually accepted by the platform.
pub(crate) const DISPATCH_CUTS: &str = "dispatch-thread-cuts";

/// Whether the direct dispatches at an encoder boundary suffice for a
/// part, whoever ran last on the device. Skip the lock for small work.
pub(crate) fn early_grid(part: Part, parts: Option<&Parts>) -> bool {
    let Some(n) = part.threads.filter(|&n| n >= MIN_THREADS) else {
        return false;
    };
    let limit = match parts {
        None => Some(FIRST_THREADS),
        Some(parts) => parts.ahead.lock().thread_limit(),
    };
    limit.is_some_and(|limit| n >= limit)
}

/// The walk of a buffer's parts committed and not seen complete above which the walk waits,
/// where nothing estimates their GPU time yet (no part of the buffer is seen complete, and no
/// buffer of its queue was measured): on the UHD Graphics 630 of a Mac mini 2018 host, a part of
/// an ML burst's compute encoders took 37 to 69 times its walk in GPU time (lane splitcut's
/// reading of job 38035), so 1 ms of walk is about 55 ms of its GPU's. Chosen, not measured.
pub(crate) const PACE_UNKNOWN_WALK: Duration = Duration::from_millis(1);

/// The longest a walk waits at one cut with none of its parts seen complete ("How far ahead of
/// the GPU"), after which it goes on unpaced to its end, as a walk did before it was paced: a
/// bound on a wait whose completion never comes. A part's own GPU time is what a wait for it
/// needs. On a UHD Graphics 630 under Windows, a part of the image analysis that macOS runs
/// after a start took 523 and 526 ms: with a bound of 500 ms the walk went on unpaced, filled its
/// queue ([`TAKE_IN_FLIGHT_MAX`](super::cmdbuf::TAKE_IN_FLIGHT_MAX)) and committed all the rest as
/// one part, for which WindowServer's buffers waited: of 1.1 s, and of 1.4 s in a boot of a build
/// whose walk also waited for a part that outlasted its estimate (measured, a boot each). 2 s is as
/// long as Windows lets one piece of GPU work run by default before it resets the GPU. Chosen, not
/// measured.
pub(crate) const PACE_WAIT_MOST: Duration = Duration::from_secs(2);

/// The GPU time of the parts of dispatches seen complete that an estimate by threads takes
/// ([`ThreadRate`]): a short part says little of the next. On the UHD Graphics 630, the first part
/// of macOS's image analysis, one dispatch, took 0.1 ms, and by its rate the next was cut after
/// 526 ms (measured).
const THREADS_GPU_LEAST: Duration = Duration::from_millis(1);

/// The parts of dispatches seen complete that an estimate by threads takes where they are shorter
/// than [`THREADS_GPU_LEAST`] together, as a fast GPU's are.
const THREADS_PARTS_LEAST: u64 = 8;

/// The least a part of dispatches seen complete weighs in the rate of GPU time to threads
/// ([`ThreadRate::note`]), so that short parts bring it down again too. Chosen, not measured.
const THREADS_PART_WEIGHT: f64 = 1.0 / 16.0;

/// The GPU time a part of dispatches counts for at the least ([`ThreadRate::note`]): a part's GPU
/// start and end can be the same time, as each of a compute benchmark's was on KosmicKrisp
/// (measured), and such a part counts as a short one, not as unmeasured.
const THREADS_GPU_SHORTEST: Duration = Duration::from_micros(1);

/// What a walk in parts estimates a part's GPU time from by its walk ("What a part's GPU time is
/// estimated from").
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Estimate {
    /// GPU time a walk time: the buffer's parts' seen complete with GPU times, summed, against
    /// their walks summed; else the last such rate a walk of its queue measured.
    Rate(f64),
    /// None yet: no part of the buffer is seen complete, and no walk of its queue measured a rate.
    Unknown,
    /// None: the buffer's parts seen complete had no GPU times.
    Untimed,
}

/// A part of a buffer, as its GPU time is estimated ([`Pace`]).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Part {
    pub(crate) walk: Duration,
    /// The threads its dispatches start, where it holds nothing else but blits
    /// ([`Work::threads`]).
    pub(crate) threads: Option<u64>,
    /// The encoders whose ends its walk saw.
    pub(crate) encoders: u32,
    /// The bytes of its render ops ([`DrawnRate`]).
    pub(crate) drawn: u64,
    /// It holds work other than those, or render ops that were not counted.
    pub(crate) mixed: bool,
    /// It was cut for its render ops' GPU time ("A slow pass").
    pub(crate) slow: bool,
}

/// What the walk of a part counts of its dispatches, for the estimate of its GPU time ("What a
/// part's GPU time is estimated from").
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Work {
    /// The threads they start, summed.
    threads: u64,
    /// The part holds work whose threads its ops do not say.
    other: bool,
    /// The encoders ended.
    encoders: u32,
    /// The bytes of its render ops.
    drawn: u64,
    /// The part holds work other than render ops, or some that was not counted.
    mixed: bool,
    /// The part is cut for its render ops' GPU time.
    pub(crate) slow: bool,
}

impl Work {
    /// Notes a compute op that dispatches, `tag` with its `body`: one that says no thread count
    /// (an indirect dispatch, an indirect command buffer's commands) is other work.
    pub(crate) fn dispatch(&mut self, tag: u16, body: &[u8]) {
        self.mixed = true;
        let sides = match tag {
            RGFX_OP_COMPUTE_DISPATCH_THREADS => {
                (RgfxComputeOpDispatchThreads::read_from_prefix(body).ok())
                    .map(|(m, _)| [m.grid_width, m.grid_height, m.grid_depth, 1, 1, 1])
            }
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS => {
                (RgfxComputeOpDispatchThreadgroups::read_from_prefix(body).ok()).map(|(m, _)| {
                    [
                        m.threadgroups_width,
                        m.threadgroups_height,
                        m.threadgroups_depth,
                        m.threads_width,
                        m.threads_height,
                        m.threads_depth,
                    ]
                })
            }
            _ => None,
        };
        match sides {
            Some(sides) => {
                let threads = sides.into_iter().fold(1, u64::saturating_mul);
                self.threads = self.threads.saturating_add(threads);
            }
            None => self.other = true,
        }
    }

    /// Notes work other than a dispatch or a blit.
    pub(crate) fn other(&mut self) {
        self.other = true;
    }

    /// Notes `bytes` of render ops.
    pub(crate) fn drew(&mut self, bytes: usize) {
        self.drawn += bytes as u64;
    }

    /// Notes work that is no render op, or that the walk does not count: the part's GPU time is
    /// not its render ops' alone.
    pub(crate) fn mix(&mut self) {
        self.mixed = true;
    }

    /// Whether the part's render ops are so slow, at `rate`, that it is cut ("A slow pass").
    pub(crate) fn is_slow(&self, rate: &DrawnRate) -> bool {
        rate.most_in(self.drawn)
    }

    /// Notes an encoder's end.
    pub(crate) fn encoder_end(&mut self) {
        self.encoders = self.encoders.saturating_add(1);
    }

    /// The part it is of, walked for `walk`.
    pub(crate) fn part(self, walk: Duration) -> Part {
        Part {
            walk,
            threads: self.threads(),
            encoders: self.encoders,
            drawn: self.drawn,
            mixed: self.mixed,
            slow: self.slow,
        }
    }

    /// The threads its dispatches start, where the part holds nothing else but blits.
    fn threads(self) -> Option<u64> {
        (self.threads != 0 && !self.other).then_some(self.threads)
    }
}

/// The GPU time a thread of the guest's dispatches takes on the device, over all its kernels, as
/// the parts of dispatches alone last seen complete measured it ("What a part's GPU time is
/// estimated from"). A walk reads it with no lock.
#[derive(Default)]
pub(crate) struct ThreadRate {
    /// The nanoseconds a thread, its `f64`'s bits; 0 before the first.
    rate: AtomicU64,
    /// The parts it is of, for their completions alone.
    timed: Mutex<Timed>,
}

/// The parts a [`ThreadRate`] is of.
#[derive(Default)]
struct Timed {
    /// The nanoseconds a thread that they measured.
    rate: f64,
    /// Their GPU time summed, and how many they were.
    gpu: Duration,
    parts: u64,
}

impl ThreadRate {
    /// Notes a part seen complete, of `threads`, that ran on the GPU for `gpu`. The rate moves
    /// towards the part's own by the part's weight, in ratio: half of the way for a part of
    /// [`PART_GPU`], more for a longer one, and [`THREADS_PART_WEIGHT`] of it at the least. So
    /// what ran long ago is forgotten, however much it was: after hours of a game's cheap threads,
    /// two or three long parts of dear ones set it, and some fifty short ones set it back. One is
    /// there to read once the parts add up to [`THREADS_GPU_LEAST`] or are
    /// [`THREADS_PARTS_LEAST`].
    pub(crate) fn note(&self, threads: u64, gpu: Duration) {
        let gpu = gpu.max(THREADS_GPU_SHORTEST);
        let part = gpu.as_nanos() as f64 / threads.max(1) as f64;
        let mut timed = self.timed.lock();
        let weight = gpu.as_secs_f64() / (gpu + PART_GPU).as_secs_f64();
        timed.rate = match timed.parts {
            0 => part,
            _ => timed.rate * (part / timed.rate).powf(weight.max(THREADS_PART_WEIGHT)),
        };
        timed.gpu = timed.gpu.saturating_add(gpu);
        timed.parts += 1;
        if timed.gpu >= THREADS_GPU_LEAST || timed.parts >= THREADS_PARTS_LEAST {
            self.rate.store(timed.rate.to_bits(), Ordering::Relaxed);
        }
    }

    /// The nanoseconds of GPU time a thread, where enough was seen.
    fn get(&self) -> Option<f64> {
        let bits = self.rate.load(Ordering::Relaxed);
        (bits != 0).then(|| f64::from_bits(bits))
    }
}

/// The GPU time a byte of a queue's render ops takes, as its parts of those alone measured it ("A
/// slow pass"): the last one's that took more than those before it, which each one that took less
/// brings down by [`THREADS_PART_WEIGHT`] of the way in ratio, so a cheap pass between two dear
/// ones does not hide the next.
#[derive(Default)]
pub(crate) struct DrawnRate {
    /// The nanoseconds a byte, its `f64`'s bits; 0 before a part ran for a quarter of the most.
    ns: AtomicU64,
    /// The tests' own [`PASS_GPU_MOST`] in nanoseconds, where not 0.
    #[cfg(test)]
    pub(crate) most: AtomicU64,
}

impl DrawnRate {
    /// The nanoseconds a part may take ([`PASS_GPU_MOST`]; the tests may set their own).
    fn most(&self) -> f64 {
        #[cfg(test)]
        if let most @ 1.. = self.most.load(Ordering::Relaxed) {
            return most as f64;
        }
        PASS_GPU_MOST.as_nanos() as f64
    }

    /// The nanoseconds a byte, 0 while nothing measured it.
    fn ns(&self) -> f64 {
        f64::from_bits(self.ns.load(Ordering::Relaxed))
    }

    /// Notes `part`, seen complete, that ran on the GPU from `start` to `end`. One of no render
    /// ops says nothing, and one with other work too only that its render ops took no longer, so
    /// it can bring the rate down and never up.
    pub(crate) fn note(&self, part: Part, (start, end): (u64, u64)) {
        if part.drawn == 0 {
            return;
        }
        let (ran, last) = (end.saturating_sub(start).max(1) as f64, self.ns());
        let byte = ran / part.drawn as f64;
        let ns = if byte < last {
            last * (byte / last).powf(THREADS_PART_WEIGHT)
        } else if !part.mixed && ran >= self.most() / 4.0 {
            byte
        } else {
            return;
        };
        self.ns.store(ns.to_bits(), Ordering::Relaxed);
    }

    /// Whether `bytes` of render ops are estimated at the most a part may take.
    pub(crate) fn most_in(&self, bytes: u64) -> bool {
        let ns = self.ns();
        ns != 0.0 && bytes as f64 * ns >= self.most()
    }

    /// Whether the walk looks at each op of a pass at whether to cut it ([`LOOK_BYTES`]).
    pub(crate) fn looks_at_each(&self) -> bool {
        self.most_in(4 * LOOK_BYTES)
    }
}

/// What a walk estimates its parts' GPU time from ("What a part's GPU time is estimated from"):
/// one of dispatches by its threads, any other by its walk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pace {
    pub(crate) walk: Estimate,
    /// The nanoseconds of GPU time a thread ([`ThreadRate`]).
    pub(crate) thread: Option<f64>,
    /// Where the buffer is a long one, a part of dispatches of it having run for [`PART_LONG`] or
    /// more ("Long buffers"), the nanoseconds of GPU time an encoder of its parts of dispatches
    /// took, the longest part's aside: 0 while no other is seen complete. None for the cut of a
    /// walk that isn't paced.
    pub(crate) long: Option<f64>,
}

impl Pace {
    /// The estimated GPU time of `part` in nanoseconds; `None` where nothing measures one yet.
    fn gpu(self, part: Part) -> Option<f64> {
        match (part.threads, self.walk) {
            (Some(threads), _) => self.thread.map(|ns| threads as f64 * ns),
            (None, Estimate::Rate(rate)) => Some(part.walk.as_nanos() as f64 * rate),
            (None, _) => None,
        }
    }

    /// Whether a walk behind incomplete work its queue committed cuts `part`, as walked so far, at
    /// an encoder's end ("How many parts").
    pub(crate) fn cuts(self, part: Part) -> bool {
        if self.walk == Estimate::Untimed {
            return false;
        }
        if let Some(encoder) = self.long
            && part.threads.is_some()
            && part.encoders >= LONG_ENCODERS
            && f64::from(part.encoders) * encoder >= LONG_PART_GPU.as_nanos() as f64
        {
            return true;
        }
        match self.gpu(part) {
            Some(gpu) => gpu >= PART_GPU.as_nanos() as f64 || part.walk >= PART_WALK_MOST,
            None => part.walk >= SPLIT_AFTER,
        }
    }

    /// Whether a walk waits before it goes on, its parts `out` committed and not seen complete,
    /// the oldest of them committed `oldest` ago ("How far ahead of the GPU"): their estimated GPU
    /// time is over [`PACE_AHEAD`], the walk of those nothing estimates yet is over
    /// [`PACE_UNKNOWN_WALK`], or the oldest is as old as [`PACE_AHEAD`]; whatever they are where the
    /// buffer is a long one or one of them was cut as a slow pass's. One part out never holds a
    /// walk: the GPU runs it while the walk walks the next.
    pub(crate) fn waits(self, out: impl ExactSizeIterator<Item = Part>, oldest: Duration) -> bool {
        if out.len() < 2 || self.walk == Estimate::Untimed {
            return false;
        }
        if self.long.is_some() {
            return true;
        }
        let (mut gpu, mut unknown) = (0.0, Duration::ZERO);
        for part in out {
            if part.slow {
                return true;
            }
            match self.gpu(part) {
                Some(ns) => gpu += ns,
                None => unknown = unknown.saturating_add(part.walk),
            }
        }
        gpu > PACE_AHEAD.as_nanos() as f64 || unknown > PACE_UNKNOWN_WALK || oldest >= PACE_AHEAD
    }
}

/// How long a walk's wait has gone with none of its parts seen complete ([`PACE_WAIT_MOST`]):
/// how many were seen complete when the count last rose, and when that was.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Progress {
    completed: Option<u64>,
    at: MonoTime,
}

impl From<MonoTime> for Progress {
    /// A wait that began at `began`.
    fn from(began: MonoTime) -> Progress {
        Progress {
            completed: None,
            at: began,
        }
    }
}

impl Progress {
    /// The time since the wait's begin or the last part seen complete, at `now`, with
    /// `completed` of its parts seen complete so far.
    pub(crate) fn since(&mut self, completed: u64, now: MonoTime) -> Duration {
        match self.completed {
            Some(seen) if seen == completed => {}
            None => self.completed = Some(completed),
            Some(_) => {
                self.completed = Some(completed);
                self.at = now;
            }
        }
        now.saturating_duration_since(self.at)
    }
}

/// A queue's last rate of GPU time to walk time, as a walk in parts of one of its buffers
/// measured it ([`Estimate::Rate`]), and the walk time of the ops of its last buffer dealt to two
/// threads ("Two threads at once").
#[derive(Default)]
pub(crate) struct QueueRate {
    /// GPU time to walk time, its `f64`'s bits; 0 before the first.
    gpu: AtomicU64,
    /// The nanoseconds a thread walked a MiB of ops in; 0 before the first.
    walk: AtomicU64,
    /// The GPU time a thread of the device's dispatches, whatever queue ran them.
    threads: Arc<ThreadRate>,
    /// The GPU time a byte of its render ops.
    pub(crate) drawn: DrawnRate,
}

impl QueueRate {
    /// A queue's, on a device whose dispatches measured `threads` so far.
    pub(crate) fn of(threads: Arc<ThreadRate>) -> QueueRate {
        QueueRate {
            threads,
            ..QueueRate::default()
        }
    }

    /// What its next walk estimates from, no part of its own seen complete.
    pub(crate) fn pace(&self) -> Pace {
        Pace {
            walk: self.get().map_or(Estimate::Unknown, Estimate::Rate),
            thread: self.threads.get(),
            long: None,
        }
    }

    /// The last rate measured, where one was.
    pub(crate) fn get(&self) -> Option<f64> {
        let bits = self.gpu.load(Ordering::Relaxed);
        (bits != 0).then(|| f64::from_bits(bits))
    }

    /// Notes `rate`, a walk's measure.
    pub(crate) fn set(&self, rate: f64) {
        if rate.is_finite() && rate > 0.0 {
            self.gpu.store(rate.to_bits(), Ordering::Relaxed);
        }
    }

    /// Notes that the chunks of a buffer dealt to two threads, `bytes` of ops, were walked in
    /// `walk`, both threads' walks summed.
    pub(crate) fn dealt(&self, bytes: usize, walk: Duration) {
        if let Some(ns) = (walk.as_nanos() << 20).checked_div(bytes as u128) {
            let ns = u64::try_from(ns).unwrap_or(u64::MAX);
            self.walk.store(ns, Ordering::Relaxed);
        }
    }

    /// The bytes of ops a thread walks in `span`, at the rate of the queue's last dealt buffer;
    /// none before one was walked.
    pub(crate) fn dealt_in(&self, span: Duration) -> Option<usize> {
        let ns = u128::from(self.walk.load(Ordering::Relaxed));
        let bytes = (span.as_nanos() << 20).checked_div(ns)?;
        Some(usize::try_from(bytes).unwrap_or(usize::MAX))
    }
}

/// The contexts with a buffer whose parts are out, and the commits and range messages of each
/// context under way (the module docs).
#[derive(Default)]
pub(crate) struct SplitGate {
    contexts: Mutex<HashMap<u32, Gate>>,
    changed: Condvar,
}

/// One context's gate.
#[derive(Default)]
struct Gate {
    /// A buffer of the context has parts out.
    split: bool,
    /// The context's commits and range messages under way.
    under_way: usize,
    /// The range messages that came while `split`, carried out at its end in the order they
    /// came.
    deferred: Vec<RangeOp>,
    /// The commits waiting for `split`'s end.
    waiting: usize,
    /// The buffers waiting to take the gate for their parts ([`SplitGate::split`]).
    splitting: usize,
}

impl SplitGate {
    /// A command buffer of `context` is to be committed: waits, with no lock of the caller's
    /// held, while a buffer of the context has parts out, and holds a split of the context off
    /// until the answer drops, after the commit.
    pub(crate) fn commit(self: &Arc<Self>, context: u32) -> UnderWay {
        let mut contexts = self.contexts.lock();
        if let Some(g) = contexts.get_mut(&context).filter(|g| g.split) {
            g.waiting += 1;
            let mut open = OpenWait::new("split-commit");
            while contexts.get(&context).is_some_and(|g| g.split) {
                open.wait(&self.changed, &mut contexts, |_| {
                    format!(
                        "a command buffer of context {context} waits to commit after one whose \
                         parts are out"
                    )
                });
            }
            contexts.entry(context).or_default().waiting -= 1;
        }
        contexts.entry(context).or_default().under_way += 1;
        UnderWay {
            gate: Arc::clone(self),
            context,
        }
    }

    /// Carries out `op`, a range message of `context`'s: now, holding a split of the context off
    /// meanwhile, unless a buffer of the context has parts out, after whose last commit it is
    /// carried out then, on that thread. It waits for nothing.
    pub(crate) fn range(self: &Arc<Self>, context: u32, op: RangeOp) {
        {
            let mut contexts = self.contexts.lock();
            let gate = contexts.entry(context).or_default();
            if gate.split {
                gate.deferred.push(op);
                return;
            }
            gate.under_way += 1;
        }
        let under_way = UnderWay {
            gate: Arc::clone(self),
            context,
        };
        op();
        drop(under_way);
    }

    /// The gate of `context` for a buffer's parts, where no buffer of the context has parts out
    /// and no commit or range message of it is under way; `None` otherwise.
    pub(crate) fn try_split(self: &Arc<Self>, context: u32) -> Option<SplitHold> {
        let mut contexts = self.contexts.lock();
        let gate = contexts.entry(context).or_default();
        if gate.split || gate.under_way > 0 {
            return None;
        }
        gate.split = true;
        Some(SplitHold {
            gate: Arc::clone(self),
            context,
        })
    }

    /// The gate of `context` for a buffer's parts, once no buffer of the context has parts out
    /// and no commit or range message of it is under way: waits, with no lock of the caller's
    /// held. Taken by a buffer dealt to two threads at once ("Two threads at once") whose parts
    /// could not take it as they were walked ([`Self::try_split`]), at the walk's end, once every
    /// wait of its commit is met: a buffer whose parts are out commits its last part, and a
    /// commit or range message under way ends, waiting for nothing of it.
    pub(crate) fn split(self: &Arc<Self>, context: u32) -> SplitHold {
        let mut open = OpenWait::new("split-parts");
        let mut contexts = self.contexts.lock();
        loop {
            let gate = contexts.entry(context).or_default();
            if !gate.split && gate.under_way == 0 {
                gate.split = true;
                return SplitHold {
                    gate: Arc::clone(self),
                    context,
                };
            }
            gate.splitting += 1;
            open.wait(&self.changed, &mut contexts, |_| {
                format!(
                    "a command buffer of context {context} waits to commit its parts after the \
                     context's commits under way"
                )
            });
            contexts.entry(context).or_default().splitting -= 1;
        }
    }

    /// The gate of `context` is free and holds nothing, so its entry goes.
    fn prune(contexts: &mut HashMap<u32, Gate>, context: u32) {
        if contexts.get(&context).is_some_and(|g| {
            !g.split
                && g.under_way == 0
                && g.deferred.is_empty()
                && g.waiting == 0
                && g.splitting == 0
        }) {
            contexts.remove(&context);
        }
    }

    /// Whether a buffer of `context` waits for the last commit of the context's buffer whose parts
    /// are out: a commit, or a buffer dealt to two threads that is to take the gate for its parts
    /// ([`Self::split`]).
    pub(crate) fn holds_back(&self, context: u32) -> bool {
        (self.contexts.lock().get(&context)).is_some_and(|g| g.waiting > 0 || g.splitting > 0)
    }

    /// How many commits of `context` wait for a buffer's parts (for the tests).
    #[cfg(test)]
    pub(crate) fn waiting(&self, context: u32) -> usize {
        self.contexts.lock().get(&context).map_or(0, |g| g.waiting)
    }
}

/// A commit or range message of a context under way ([`SplitGate::commit`],
/// [`SplitGate::range`]), which holds a split of the context off until it drops.
pub(crate) struct UnderWay {
    gate: Arc<SplitGate>,
    context: u32,
}

impl Drop for UnderWay {
    /// The last commit or range message under way lets a buffer waiting to take the gate go
    /// ([`SplitGate::split`]).
    fn drop(&mut self) {
        let mut contexts = self.gate.contexts.lock();
        if let Some(g) = contexts.get_mut(&self.context) {
            g.under_way -= 1;
            if g.under_way == 0 && g.splitting > 0 {
                self.gate.changed.notify_all();
            }
        }
        SplitGate::prune(&mut contexts, self.context);
    }
}

/// A buffer's hold of its context's gate while its parts are out ([`SplitGate::try_split`]):
/// dropped after its last commit, or where its walk stops, it carries out the range messages
/// that came meanwhile, in the order they came, and then lets the context's commits go.
pub(crate) struct SplitHold {
    gate: Arc<SplitGate>,
    context: u32,
}

impl Drop for SplitHold {
    fn drop(&mut self) {
        loop {
            let deferred = {
                let mut contexts = self.gate.contexts.lock();
                let Some(g) = contexts.get_mut(&self.context) else {
                    return;
                };
                if g.deferred.is_empty() {
                    g.split = false;
                    SplitGate::prune(&mut contexts, self.context);
                    self.gate.changed.notify_all();
                    return;
                }
                std::mem::take(&mut g.deferred)
            };
            for op in deferred {
                op();
            }
        }
    }
}

/// What the completions of a command buffer's parts before its last found, which the last
/// part's completion makes the buffer's ([`Parts::merged`]), and how far its parts run ahead of
/// the GPU, which its walk waits on ([`Parts::wait_ahead`]).
#[derive(Default)]
pub(crate) struct Parts {
    seen: Mutex<Seen>,
    ahead: Mutex<Ahead>,
    /// Woken as a part the walk counts is seen complete.
    moved: Condvar,
    /// Its queue's rate of GPU time to walk time, which its parts' completions update.
    rate: Arc<QueueRate>,
}

#[derive(Default)]
struct Seen {
    /// The GPU start of the first part that has GPU times.
    gpu_start: Option<u64>,
    /// The GPU time of the parts seen that have GPU times, summed: each one's end less its start.
    gpu_busy: u64,
    /// The error of the first part that failed.
    error: Option<NsErrorText>,
}

/// How far a walk's parts run ahead of the GPU ("How far ahead of the GPU"): of the parts it cut
/// with their walk's time ([`Parts::part_handler`]).
#[derive(Default)]
struct Ahead {
    /// Direct threads for the next part as measured on this buffer.
    dispatch_limit: Option<u64>,
    /// Those committed and not seen complete, and when each was committed, the oldest first: a
    /// queue's parts are seen complete in their commit order.
    out: VecDeque<(Part, MonoTime)>,
    /// One was seen complete.
    seen: bool,
    /// The walks of those seen complete with GPU times, summed.
    timed_walk: Duration,
    /// Their GPU times, summed.
    timed_gpu: Duration,
    /// How many were seen complete.
    completed: u64,
    /// One failed.
    failed: bool,
    /// The GPU time of those of dispatches alone, summed, and their encoders.
    dispatched: (Duration, u32),
    /// The longest of those, the same of it.
    longest: (Duration, u32),
}

impl Ahead {
    /// A program can change the cost of a thread in the middle of
    /// a command buffer. Fit a part to the most recent completed part,
    /// shrinking at once but growing at most twofold. A long run of
    /// cheap dispatches cannot hide an expensive one, and the first
    /// short sample cannot release an entire buffer.
    fn timed_dispatch(&mut self, n: u64, gpu: Duration) {
        let target = DISPATCH_SLICE.as_nanos() * u128::from(n);
        let estimate = target / gpu.max(THREADS_GPU_SHORTEST).as_nanos();
        let previous = self.dispatch_limit.unwrap_or(FIRST_THREADS);
        self.dispatch_limit = Some(
            u64::try_from(estimate)
                .unwrap_or(u64::MAX)
                .clamp(MIN_THREADS, MAX_THREADS.min(previous * 2)),
        );
    }

    /// Until a part answers use the first limit. For an untimed part
    /// the walk's own pacing remains in charge.
    fn thread_limit(&self) -> Option<u64> {
        if self.seen {
            self.dispatch_limit
        } else {
            Some(FIRST_THREADS)
        }
    }

    /// Never wait for the only part out. The ordinary cancellation and
    /// progress checks apply to this wait just as to a wait by walk time.
    fn dispatches_in_flight(&self) -> bool {
        if self.out.len() < 2 {
            return false;
        }
        let Some(limit) = self.thread_limit() else {
            return false;
        };
        let mut pending = 0_u64;
        for (part, _) in &self.out {
            let Some(n) = part.threads else { return false };
            pending = pending.saturating_add(n);
        }
        pending > limit
    }

    /// The walk's estimate by its walk: its parts' own rate, else, where none was seen complete,
    /// its queue's.
    fn estimate(&self, queue: &QueueRate) -> Estimate {
        if !self.timed_walk.is_zero() {
            return Estimate::Rate(self.timed_gpu.as_secs_f64() / self.timed_walk.as_secs_f64());
        }
        if self.seen {
            return Estimate::Untimed;
        }
        queue.pace().walk
    }

    /// What the walk estimates its parts' GPU time from ([`Pace`]).
    fn pace(&self, queue: &QueueRate) -> Pace {
        let ((ran, encoders), longest) = (self.dispatched, self.longest);
        let others = ran.saturating_sub(longest.0).as_nanos() as f64;
        let mean = others / f64::from(encoders.saturating_sub(longest.1).max(1));
        Pace {
            walk: self.estimate(queue),
            long: (longest.0 >= PART_LONG).then_some(mean),
            ..queue.pace()
        }
    }
}

impl Parts {
    /// A buffer's parts, on a queue whose rate of GPU time to walk time is `rate`.
    pub(crate) fn on(rate: Arc<QueueRate>) -> Parts {
        Parts {
            rate,
            ..Parts::default()
        }
    }

    /// The completion handler of a part before the last: it notes what the part's completion
    /// found, then lets `keep` go (the part's place among its queue's command buffers). A part cut
    /// with what its GPU time is estimated from and its commit's time, `cut`, counts as out from
    /// then to its completion, which notes its GPU time against its walk and its threads ("How far
    /// ahead of the GPU"); one cut without (a chunk walked at once with others) counts for none of
    /// it.
    pub(crate) fn part_handler<K: Send + 'static>(
        self: &Arc<Self>,
        keep: K,
        cut: Option<(Part, MonoTime)>,
    ) -> CompletedHandler {
        if let Some(cut) = cut {
            self.ahead.lock().out.push_back(cut);
        }
        let parts = Arc::clone(self);
        Box::new(move |info: CompletedInfo| {
            let mut seen = parts.seen.lock();
            if let Some((start, end)) = info.gpu_times_ns {
                seen.gpu_start.get_or_insert(start);
                seen.gpu_busy = seen.gpu_busy.saturating_add(end.saturating_sub(start));
            }
            if let Some((part, _)) = cut {
                let mut ahead = parts.ahead.lock();
                ahead.out.pop_front();
                ahead.seen = true;
                ahead.completed += 1;
                ahead.failed |= info.error.is_some();
                if let (Some(ran), None) = (info.gpu_times_ns, &info.error) {
                    parts.rate.drawn.note(part, ran);
                }
                if let Some((start, end)) = info.gpu_times_ns
                    && !part.walk.is_zero()
                {
                    ahead.timed_walk = ahead.timed_walk.saturating_add(part.walk);
                    let gpu = Duration::from_nanos(end.saturating_sub(start));
                    if let Some(threads) = part.threads {
                        parts.rate.threads.note(threads, gpu);
                        ahead.timed_dispatch(threads, gpu);
                        let (ran, encoders) = &mut ahead.dispatched;
                        *ran = ran.saturating_add(gpu);
                        *encoders = encoders.saturating_add(part.encoders);
                        if gpu >= PART_LONG && ahead.longest.0 < PART_LONG {
                            reims_vgpu_vulkan::answer::count_measure(LONG_BUFFERS);
                        }
                        ahead.longest = ahead.longest.max((gpu, part.encoders));
                    }
                    ahead.timed_gpu = ahead.timed_gpu.saturating_add(gpu);
                    let rate = ahead.timed_gpu.as_secs_f64() / ahead.timed_walk.as_secs_f64();
                    parts.rate.set(rate);
                }
                drop(ahead);
                parts.moved.notify_all();
            }
            if seen.error.is_none() {
                seen.error = info.error;
            }
            drop(seen);
            drop(keep);
        })
    }

    /// How many of the walk's parts are committed and not seen complete.
    pub(crate) fn out(&self) -> usize {
        self.ahead.lock().out.len()
    }

    /// What the walk estimates its parts' GPU time from ([`Pace`]).
    pub(crate) fn pace(&self) -> Pace {
        self.ahead.lock().pace(&self.rate)
    }

    /// Waits, with no lock of the caller's held, while the walk's parts run so far ahead of the
    /// GPU that it is to wait ([`Pace::waits`]), its estimate taken again as each part is seen
    /// complete and the oldest out's age at `now`, in slices of [`WAIT_SLICE`] at most, until
    /// `over`, handed how many of the parts were seen complete so far, says the wait ends (a
    /// reset, its queue's end, [`PACE_WAIT_MOST`] passed with none seen complete). Whether the
    /// walk may go on paced: `false` where `over` ended the wait, or a part failed.
    pub(crate) fn wait_ahead(
        &self,
        now: impl Fn() -> MonoTime,
        over: impl Fn(u64) -> bool,
    ) -> bool {
        let mut ahead = self.ahead.lock();
        loop {
            if ahead.failed {
                return false;
            }
            let oldest = (ahead.out.front()).map_or(Duration::ZERO, |&(_, at)| {
                now().saturating_duration_since(at)
            });
            let pace = ahead.pace(&self.rate);
            if !ahead.dispatches_in_flight()
                && !pace.waits(ahead.out.iter().map(|&(part, _)| part), oldest)
            {
                return true;
            }
            if over(ahead.completed) {
                return false;
            }
            let _ = self.moved.wait_for(&mut ahead, WAIT_SLICE);
        }
    }

    /// `handler`, the last part's, handed the whole buffer's outcome: the first failed part's
    /// error, and status, where a part before the last failed, else the last part's; and GPU
    /// times that start at the first part's start and span every part's GPU time summed, ending no
    /// later than the last part's end (the module docs, "Its GPU times"). The platform runs
    /// a queue's completion handlers in its commit order, so every part before the last has been
    /// seen. While `handler` runs, this thread reads the last part's own GPU end
    /// ([`last_part_end`]).
    pub(crate) fn merged(self: Arc<Self>, handler: CompletedHandler) -> CompletedHandler {
        Box::new(move |mut info: CompletedInfo| {
            let seen = std::mem::take(&mut *self.seen.lock());
            if let Some(error) = seen.error {
                info.error = Some(error);
                info.status = CommandBufferStatus::ERROR;
            }
            let last_end = info.gpu_times_ns.map_or(0, |(_, end)| end);
            if let (Some(first), Some((start, end))) = (seen.gpu_start, info.gpu_times_ns) {
                let busy = seen.gpu_busy.saturating_add(end.saturating_sub(start));
                let first = first.min(end);
                info.gpu_times_ns = Some((first, first.saturating_add(busy).min(end)));
            }
            let before = LAST_PART_END.replace(Some(last_end));
            handler(info);
            LAST_PART_END.set(before);
        })
    }
}

thread_local! {
    /// The last part's own GPU end of the buffer whose handler [`Parts::merged`] runs on this
    /// thread now ([`last_part_end`]).
    static LAST_PART_END: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Where this thread runs the handler of a buffer the walk could cut into parts, inside
/// [`Parts::merged`]: its last part's own GPU end, as the platform gave it, 0 where it gave none.
/// The buffer's merged times end its parts' GPU time summed after its first part's start, so the
/// two differ by the GPU's gaps between its parts (the module docs, "Its GPU times"). `None` on
/// any other thread, or outside the handler.
pub(crate) fn last_part_end() -> Option<u64> {
    LAST_PART_END.get()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    /// When the tests' parts are committed, and when they wait, unless they say otherwise.
    const AT: MonoTime = MonoTime::from_nanos(1_000_000_000);

    /// Later cuts do not run the queue out of slots and leave one long tail.
    #[test]
    fn a_peer_leaves_room_for_the_last_part() {
        assert!(!fits_share(100, 100, 0));
        assert!(!fits_share(101, 50, 1));
        assert!(fits_share(101, 51, 1));
        assert!(fits_share(u64::MAX, 1 << 63, 1));
        let mut slots = 7;
        let mut left = 101;
        let mut size = 0;
        let mut parts = Vec::new();
        for _ in 0..101 {
            size += 1;
            if fits_share(left, size, slots) {
                left -= size;
                slots -= 1;
                parts.push(size);
                size = 0;
            }
        }
        parts.push(size);
        assert_eq!(parts, [13, 13, 13, 13, 13, 12, 12, 12]);
    }

    /// Very small or unknown grids do not bound a walk. The budget belongs
    /// to one command buffer and is bounded in both directions.
    #[test]
    fn an_early_grid_cut_tracks_completed_dispatches_only() {
        let walk = Duration::from_micros(10);
        let part = |n| of_threads(walk, n);
        assert!(!early_grid(by_walk(walk), None));
        assert!(!early_grid(part(FIRST_THREADS - 1), None));
        assert!(early_grid(part(FIRST_THREADS), None));

        let parts = Arc::new(Parts::default());
        let a = parts.part_handler((), Some((part(FIRST_THREADS), AT)));
        assert!(!parts.ahead.lock().dispatches_in_flight());
        let b = parts.part_handler((), Some((part(FIRST_THREADS), AT)));
        assert!(parts.ahead.lock().dispatches_in_flight());
        a(completed(Some(DISPATCH_SLICE * 16)));
        assert!(!parts.ahead.lock().dispatches_in_flight());
        assert_eq!(parts.ahead.lock().thread_limit(), Some(MIN_THREADS));
        b(completed(Some(Duration::from_micros(1))));
        assert!(!early_grid(part(MIN_THREADS - 1), Some(&parts)));

        let quick = Arc::new(Parts::default());
        quick.part_handler((), Some((part(FIRST_THREADS), AT)))(completed(Some(walk)));
        assert_eq!(quick.ahead.lock().thread_limit(), Some(2 * FIRST_THREADS));
        for n in [2, 4, 8, 16] {
            let item = (part(n * FIRST_THREADS), AT);
            quick.part_handler((), Some(item))(completed(Some(walk)));
        }
        assert_eq!(quick.ahead.lock().thread_limit(), Some(MAX_THREADS));
        assert!(early_grid(part(u64::MAX), Some(&quick)));
        let untimed = Arc::new(Parts::default());
        untimed.part_handler((), Some((part(FIRST_THREADS), AT)))(completed(None));
        assert!(!early_grid(part(u64::MAX), Some(&untimed)));
    }

    #[test]
    fn a_new_dispatch_cost_replaces_the_run_before_it() {
        let mut ahead = Ahead {
            seen: true,
            ..Ahead::default()
        };
        for _ in 0..48 {
            ahead.timed_dispatch(FIRST_THREADS, Duration::from_micros(10));
        }
        assert_eq!(ahead.thread_limit(), Some(MAX_THREADS));
        ahead.timed_dispatch(MAX_THREADS, DISPATCH_SLICE * 32);
        assert_eq!(ahead.thread_limit(), Some(MAX_THREADS / 32));
        ahead.timed_dispatch(MAX_THREADS / 32, Duration::from_micros(5));
        assert_eq!(ahead.thread_limit(), Some(MAX_THREADS / 16));
        ahead.timed_dispatch(u64::MAX, Duration::MAX);
        assert_eq!(ahead.thread_limit(), Some(MIN_THREADS));
        ahead.timed_dispatch(u64::MAX, Duration::ZERO);
        assert_eq!(ahead.thread_limit(), Some(2 * MIN_THREADS));
    }

    /// A part estimated by its walk alone.
    fn by_walk(walk: Duration) -> Part {
        Part {
            walk,
            encoders: 1,
            ..Part::default()
        }
    }

    /// A part of dispatches of `threads`, walked `walk`.
    fn of_threads(walk: Duration, threads: u64) -> Part {
        Part {
            threads: Some(threads),
            ..by_walk(walk)
        }
    }

    /// Render ops are slow only once a part of them alone ran for a quarter of the most, and by the
    /// dearest of late: cheap parts between bring the rate down little by little. A slow part holds
    /// a walk with two out.
    #[test]
    fn render_ops_are_slow_by_what_their_queue_measured() {
        let ms = |ms: u64| (7, 7 + ms * 1_000_000);
        let rate = DrawnRate::default();
        let of = |drawn| Part {
            drawn,
            ..Part::default()
        };
        let mixed = Part {
            mixed: true,
            ..of(1_000)
        };
        rate.note(of(0), ms(900));
        rate.note(mixed, ms(900));
        rate.note(of(1_000), ms(124));
        assert!(!rate.most_in(u64::MAX), "nothing was slow yet");
        rate.note(of(1_000), ms(1_000));
        assert!(rate.most_in(500) && !rate.most_in(499) && rate.looks_at_each());
        rate.note(of(1_000), ms(1));
        assert!(rate.most_in(1_000), "one cheap part hides no dear one");
        for _ in 0..40 {
            rate.note(mixed, ms(1));
        }
        assert!(
            !rate.most_in(300_000),
            "cheap ones set it in the end, mixed or not"
        );

        let mut work = Work::default();
        work.drew(64);
        let part = work.part(Duration::ZERO);
        assert_eq!((part.drawn, part.mixed), (64, false));
        work.mix();
        assert!(work.part(Duration::ZERO).mixed);
        let of = |slow| Part {
            slow,
            ..by_walk(Duration::from_micros(1))
        };
        let pace = paced(Estimate::Unknown);
        assert!(!pace.waits([of(false); 2].into_iter(), Duration::ZERO));
        assert!(pace.waits([of(false), of(true)].into_iter(), Duration::ZERO));
        assert!(!pace.waits([of(true)].into_iter(), Duration::ZERO));
    }

    /// A walk's estimates by its parts' walks alone.
    fn paced(walk: Estimate) -> Pace {
        Pace {
            walk,
            thread: None,
            long: None,
        }
    }

    /// Whether a walk waits with `out` parts out, walked `walk` summed, the oldest `oldest` old.
    fn waits(estimate: Estimate, out: usize, walk: Duration, oldest: Duration) -> bool {
        let mut parts = vec![by_walk(Duration::ZERO); out];
        parts[0].walk = walk;
        paced(estimate).waits(parts.into_iter(), oldest)
    }

    /// A part's completion with no error, its GPU time `gpu` where the platform gave one.
    fn completed(gpu: Option<Duration>) -> CompletedInfo {
        CompletedInfo {
            status: CommandBufferStatus::COMPLETED,
            error: None,
            gpu_times_ns: gpu.map(|gpu| (0, gpu.as_nanos() as u64)),
            submitted_ns: None,
        }
    }

    /// While a buffer of a context has parts out, a commit of the context waiting at the gate, or
    /// a buffer dealt to two threads waiting to take it, holds the context back
    /// ([`SplitGate::holds_back`]), and nothing else does: a walk in parts then goes on unpaced.
    #[test]
    fn a_commit_or_split_waiting_at_the_gate_holds_its_context_back() {
        let gate = Arc::new(SplitGate::default());
        assert!(!gate.holds_back(1));
        let hold = gate.try_split(1).expect("the gate is free");
        gate.range(1, Box::new(|| {}));
        assert!(!gate.holds_back(1), "a range message waits for no one");
        std::thread::scope(|scope| {
            let commit = scope.spawn(|| drop(gate.commit(1)));
            assert!(crate::graphics::tests::eventually(|| gate.holds_back(1)));
            assert!(!gate.holds_back(2), "another context");
            drop(hold);
            commit.join().unwrap();
        });
        assert!(!gate.holds_back(1));
        let hold = gate.try_split(1).expect("the gate is free");
        std::thread::scope(|scope| {
            let split = scope.spawn(|| drop(gate.split(1)));
            assert!(crate::graphics::tests::eventually(|| gate.holds_back(1)));
            drop(hold);
            split.join().unwrap();
        });
        assert!(!gate.holds_back(1));
    }

    /// A buffer's take of its context's gate for its parts waits while a commit of the context is
    /// under way, and while another buffer of it has parts out, and takes the gate once that
    /// ended; the gate's entry goes once it is let go.
    #[test]
    fn a_take_of_the_gate_waits_for_commits_under_way_and_parts_out() {
        let gate = Arc::new(SplitGate::default());
        for parts_out in [false, true] {
            let commit = (!parts_out).then(|| gate.commit(1));
            let hold = parts_out.then(|| gate.try_split(1).expect("the gate is free"));
            let took = AtomicBool::new(false);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let _hold = gate.split(1);
                    took.store(true, Ordering::Release);
                });
                let splitting = || (gate.contexts.lock().get(&1)).map_or(0, |g| g.splitting);
                assert!(
                    crate::graphics::tests::eventually(|| splitting() == 1),
                    "never waited (parts out: {parts_out})"
                );
                assert!(
                    !took.load(Ordering::Acquire),
                    "taken early (parts out: {parts_out})"
                );
                drop((commit, hold));
            });
            assert!(took.load(Ordering::Acquire));
            assert!(gate.contexts.lock().is_empty(), "its entry gone");
        }
    }

    /// A commit of a context waits while a buffer of it has parts out, and a commit of another
    /// context does not.
    #[test]
    fn a_commit_waits_for_its_context_s_parts_alone() {
        let gate = Arc::new(SplitGate::default());
        let hold = gate.try_split(1).expect("the gate is free");
        drop(gate.commit(2));
        let went = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _commit = gate.commit(1);
                went.store(true, Ordering::Release);
            });
            let waits = crate::graphics::tests::eventually(|| gate.waiting(1) == 1);
            assert!(waits, "never waited for the parts");
            assert!(!went.load(Ordering::Acquire), "committed between the parts");
            drop(hold);
        });
        assert!(went.load(Ordering::Acquire));
    }

    /// No buffer splits while another commit or range message of its context is under way, or
    /// another buffer of it has parts out.
    #[test]
    fn a_split_waits_for_nothing_and_takes_a_free_gate_alone() {
        let gate = Arc::new(SplitGate::default());
        let commit = gate.commit(1);
        assert!(gate.try_split(1).is_none(), "split beside a commit");
        drop(commit);
        let hold = gate.try_split(1).expect("the gate is free");
        assert!(
            gate.try_split(1).is_none(),
            "two buffers' parts out at once"
        );
        assert!(gate.try_split(2).is_some(), "another context's gate");
        drop(hold);
        assert!(gate.try_split(1).is_some());
        assert!(gate.contexts.lock().is_empty(), "a free gate's entry stays");
    }

    /// A range message that comes while a buffer's parts are out is carried out at the last
    /// part's commit, in the order they came, before the context's other commits go; one that
    /// comes with none out is carried out at once.
    #[test]
    fn a_range_message_comes_wholly_before_or_after_a_buffer_s_parts() {
        let gate = Arc::new(SplitGate::default());
        let done = Arc::new(Mutex::new(Vec::new()));
        let range = |n: u32| {
            let done = Arc::clone(&done);
            Box::new(move || done.lock().push(n)) as RangeOp
        };
        gate.range(1, range(1));
        assert_eq!(*done.lock(), [1]);
        let hold = gate.try_split(1).unwrap();
        gate.range(1, range(2));
        gate.range(1, range(3));
        gate.range(2, range(4));
        assert_eq!(*done.lock(), [1, 4], "carried out while the parts are out");
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _commit = gate.commit(1);
                done.lock().push(5);
            });
            let waits = crate::graphics::tests::eventually(|| gate.waiting(1) == 1);
            assert!(waits, "the commit never waited for the parts");
            drop(hold);
        });
        assert_eq!(*done.lock(), [1, 4, 2, 3, 5]);
    }

    fn error(code: i64) -> NsErrorText {
        NsErrorText {
            domain: "MTLCommandBufferErrorDomain".to_owned(),
            code,
            description: String::new(),
        }
    }

    /// The whole buffer's outcome: the first failed part's error, and GPU times that start at the
    /// first part's start and span the parts' GPU time summed, no later than the last part's end:
    /// the gaps between parts, where the GPU waited for the walk, are not the buffer's.
    #[test]
    fn a_buffer_s_outcome_is_all_its_parts() {
        let outcome = |parts: [CompletedInfo; 3]| {
            let p = Arc::new(Parts::default());
            let [first, second, last] = parts;
            p.part_handler((), None)(first);
            p.part_handler((), None)(second);
            let got = Arc::new(Mutex::new(None));
            let into = Arc::clone(&got);
            Arc::clone(&p).merged(Box::new(move |info| *into.lock() = Some(info)))(last);
            got.lock().take().unwrap()
        };
        let ok = |start, end| CompletedInfo {
            status: CommandBufferStatus::COMPLETED,
            error: None,
            gpu_times_ns: Some((start, end)),
            submitted_ns: None,
        };
        let failed = |start, end, code| CompletedInfo {
            status: CommandBufferStatus::ERROR,
            error: Some(error(code)),
            gpu_times_ns: Some((start, end)),
            submitted_ns: None,
        };
        assert_eq!(
            outcome([ok(10, 20), ok(25, 40), ok(45, 60)]),
            ok(10, 50),
            "10 + 15 + 15 of GPU time, from the first part's start"
        );
        assert_eq!(
            outcome([ok(10, 20), failed(25, 40, 8), failed(45, 60, 3)]),
            failed(10, 50, 8),
            "the first failed part's error"
        );
        assert_eq!(
            outcome([ok(10, 20), ok(25, 40), failed(45, 60, 3)]),
            failed(10, 50, 3)
        );
        assert_eq!(
            outcome([ok(10, 30), ok(20, 45), ok(40, 60)]),
            ok(10, 60),
            "parts that overlap end no later than the last part"
        );
        let untimed = CompletedInfo {
            status: CommandBufferStatus::COMPLETED,
            error: None,
            gpu_times_ns: None,
            submitted_ns: None,
        };
        assert_eq!(
            outcome([untimed.clone(), ok(30, 40), ok(50, 60)]),
            ok(30, 50),
            "a part with no GPU times adds none"
        );
    }

    /// The handler the merge runs reads its buffer's last part's own GPU end, 0 where the last
    /// part has no GPU times, and no thread reads one outside it
    #[test]
    fn the_merged_handler_reads_the_last_part_s_own_end() {
        let read = |last: CompletedInfo| {
            let p = Arc::new(Parts::default());
            let first = CompletedInfo {
                status: CommandBufferStatus::COMPLETED,
                error: None,
                gpu_times_ns: Some((10, 20)),
                submitted_ns: None,
            };
            p.part_handler((), None)(first);
            let got = Arc::new(Mutex::new(None));
            let into = Arc::clone(&got);
            Arc::clone(&p).merged(Box::new(move |_| *into.lock() = Some(last_part_end())))(last);
            got.lock().take().unwrap()
        };
        let last = |gpu_times_ns| CompletedInfo {
            status: CommandBufferStatus::COMPLETED,
            error: None,
            gpu_times_ns,
            submitted_ns: None,
        };
        assert_eq!(read(last(Some((45, 60)))), Some(60));
        assert_eq!(read(last(None)), Some(0));
        assert_eq!(last_part_end(), None);
    }

    /// Where a walk behind incomplete work cuts its part ("How many parts"): once the part's
    /// estimated GPU time reaches [`PART_GPU`], or with nothing to estimate it from yet at
    /// [`SPLIT_AFTER`], and never where its parts had no GPU times.
    #[test]
    fn a_part_behind_incomplete_work_is_cut_at_its_estimated_gpu_time() {
        let ms = Duration::from_millis;
        let us = Duration::from_micros;
        assert!(!paced(Estimate::Rate(0.1)).cuts(by_walk(us(1_999))));
        assert!(
            paced(Estimate::Rate(0.1)).cuts(by_walk(PART_WALK_MOST)),
            "its walk's bound"
        );
        assert!(!paced(Estimate::Rate(10.0)).cuts(by_walk(us(1_599))));
        assert!(
            paced(Estimate::Rate(10.0)).cuts(by_walk(us(1_600))),
            "16 ms at 10 times its walk"
        );
        assert!(
            !paced(Estimate::Rate(55.0)).cuts(by_walk(us(290))),
            "16 ms at 55 times its walk"
        );
        assert!(paced(Estimate::Rate(55.0)).cuts(by_walk(us(291))));
        assert!(!paced(Estimate::Unknown).cuts(by_walk(us(249))));
        assert!(paced(Estimate::Unknown).cuts(by_walk(SPLIT_AFTER)));
        assert!(!paced(Estimate::Untimed).cuts(by_walk(ms(1000))));
    }

    /// Where a walk waits after a cut ("How far ahead of the GPU"): never with one part out;
    /// with two or more, while their estimated GPU time is over [`PACE_AHEAD`], or, with nothing
    /// to estimate it from yet, while their walk is over [`PACE_UNKNOWN_WALK`], or while the
    /// oldest of them was committed [`PACE_AHEAD`] ago or more; never where its parts had no GPU
    /// times.
    #[test]
    fn a_walk_waits_while_its_parts_out_run_far_ahead_of_the_gpu() {
        let ms = Duration::from_millis;
        let young = ms(15);
        assert!(
            !waits(Estimate::Rate(100.0), 1, ms(100), ms(100)),
            "one part out"
        );
        assert!(!waits(Estimate::Rate(1.0), 2, ms(16), young));
        assert!(waits(Estimate::Rate(1.0), 2, ms(17), young));
        assert!(waits(Estimate::Rate(55.0), 4, ms(1), young), "55 ms ahead");
        assert!(
            !waits(Estimate::Rate(0.5), 48, ms(30), young),
            "15 ms ahead"
        );
        assert!(
            waits(Estimate::Rate(0.5), 2, ms(1), PACE_AHEAD),
            "the oldest out that old, whatever the estimate"
        );
        assert!(!waits(Estimate::Unknown, 8, PACE_UNKNOWN_WALK, young));
        assert!(waits(
            Estimate::Unknown,
            2,
            PACE_UNKNOWN_WALK + Duration::from_nanos(1),
            young
        ));
        assert!(waits(Estimate::Unknown, 2, ms(0), PACE_AHEAD));
        assert!(!waits(Estimate::Untimed, 48, ms(1000), ms(1000)));
    }

    /// A walk's estimate is its queue's last rate until a part of its own is seen complete with
    /// GPU times, then its own parts' GPU time against their walk, which its queue keeps; parts
    /// seen complete with no GPU times leave it none.
    #[test]
    fn a_walk_estimates_from_its_own_parts_then_its_queue_s() {
        let ms = Duration::from_millis;
        let rate = Arc::new(QueueRate::default());
        let done = |gpu_times_ns| CompletedInfo {
            status: CommandBufferStatus::COMPLETED,
            error: None,
            gpu_times_ns,
            submitted_ns: None,
        };
        let parts = Arc::new(Parts::on(Arc::clone(&rate)));
        assert_eq!(parts.pace().walk, Estimate::Unknown);
        rate.set(2.0);
        assert_eq!(parts.pace().walk, Estimate::Rate(2.0), "its queue's");
        let first = parts.part_handler((), Some((by_walk(ms(1)), AT)));
        let second = parts.part_handler((), Some((by_walk(ms(3)), AT)));
        let near = |estimate: Estimate, want: f64| matches!(estimate, Estimate::Rate(r) if (r - want).abs() < 1e-9);
        first(done(Some((0, 10_000_000))));
        assert!(
            near(parts.pace().walk, 10.0),
            "10 ms of GPU for 1 ms of walk"
        );
        second(done(Some((10_000_000, 16_000_000))));
        assert!(near(parts.pace().walk, 4.0), "16 ms for 4 ms");
        assert!(
            near(Estimate::Rate(rate.get().unwrap()), 4.0),
            "kept by its queue"
        );
        let untimed = Arc::new(Parts::on(Arc::new(QueueRate::default())));
        untimed.part_handler((), Some((by_walk(ms(1)), AT)))(done(None));
        assert_eq!(untimed.pace().walk, Estimate::Untimed);
        let dealt = Arc::new(Parts::on(Arc::new(QueueRate::default())));
        dealt.part_handler((), None)(done(Some((0, 10_000_000))));
        assert_eq!(
            dealt.pace().walk,
            Estimate::Unknown,
            "a chunk dealt counts for none"
        );
    }

    /// A part of dispatches alone is estimated by its threads, whatever it took to walk
    /// ("What a part's GPU time is estimated from"): it is cut once they take [`PART_GPU`], as a
    /// UHD Graphics 630 ran 10 million threads that walked in 2 ms for half a second, or at
    /// [`PART_WALK_MOST`]; each [`SPLIT_AFTER`] until a thread's GPU time is measured, whatever
    /// rate its queue's walks measured; and never where parts have no GPU times.
    #[test]
    fn a_part_of_dispatches_is_cut_by_its_threads() {
        let us = Duration::from_micros;
        let pace = Pace {
            walk: Estimate::Rate(0.1),
            thread: Some(50.0),
            long: None,
        };
        assert!(!pace.cuts(of_threads(us(300), 319_999)));
        assert!(pace.cuts(of_threads(us(1), 320_000)), "16 ms at 50 ns");
        assert!(!pace.cuts(of_threads(us(1_999), 1)));
        assert!(pace.cuts(of_threads(PART_WALK_MOST, 1)), "its walk's bound");
        assert!(!pace.cuts(by_walk(us(300))), "other work by its walk");
        let unmeasured = paced(Estimate::Rate(0.1));
        assert!(!unmeasured.cuts(of_threads(us(249), u64::MAX)));
        assert!(unmeasured.cuts(of_threads(SPLIT_AFTER, 1)));
        assert!(!paced(Estimate::Untimed).cuts(of_threads(PART_WALK_MOST, 1)));
    }

    /// A walk waits by its parts' threads where they are of dispatches, and by the walk of those
    /// nothing estimates yet.
    #[test]
    fn a_walk_waits_by_the_threads_of_its_parts_out() {
        let (us, young) = (Duration::from_micros, Duration::from_millis(15));
        let pace = Pace {
            walk: Estimate::Rate(0.1),
            thread: Some(50.0),
            long: None,
        };
        let waits = |pace: Pace, out: [Part; 2]| pace.waits(out.into_iter(), young);
        let part = |threads| of_threads(us(100), threads);
        assert!(!waits(pace, [part(160_000), part(160_000)]), "16 ms");
        assert!(waits(pace, [part(160_000), part(160_001)]));
        assert!(!waits(pace, [part(160_000), by_walk(us(100))]));
        assert!(waits(pace, [part(320_000), by_walk(us(100))]), "both kinds");
        let unmeasured = paced(Estimate::Rate(0.1));
        let walked = |walk| of_threads(walk, 1);
        assert!(!waits(unmeasured, [walked(us(500)), walked(us(500))]));
        assert!(waits(unmeasured, [walked(us(500)), walked(us(501))]));
    }

    /// A long buffer's part of dispatches is also cut after [`LONG_ENCODERS`] encoders of
    /// [`LONG_PART_GPU`] together, and two of its parts out hold its walk, whatever the estimate
    /// says; one never does, a part of other work is cut as in any buffer, and parts with no GPU
    /// times neither cut nor hold.
    #[test]
    fn a_long_buffer_s_parts_are_short_and_two_at_the_most() {
        let us = Duration::from_micros;
        let of = |encoders| Part {
            encoders,
            ..of_threads(us(100), 1)
        };
        let short = Pace {
            walk: Estimate::Rate(0.1),
            thread: Some(1.0),
            long: None,
        };
        // A millisecond an encoder.
        let long = Pace {
            long: Some(1e6),
            ..short
        };
        assert!(!short.cuts(of(1_000)));
        assert!(!long.cuts(of(LONG_ENCODERS - 1)));
        assert!(long.cuts(of(LONG_ENCODERS)));
        let cheap = Pace {
            long: Some(8_000.0),
            ..short
        };
        assert!(!cheap.cuts(of(999)), "under 8 ms by the buffer's encoders");
        assert!(cheap.cuts(of(1_000)));
        let render = Part {
            threads: None,
            ..of(1_000)
        };
        assert!(!long.cuts(render));
        let out = |n| std::iter::repeat_n(of(1), n);
        assert!(!short.waits(out(2), Duration::ZERO));
        assert!(long.waits(out(2), Duration::ZERO));
        assert!(!long.waits(out(1), PACE_WAIT_MOST));
        let untimed = Pace {
            walk: Estimate::Untimed,
            ..long
        };
        assert!(!untimed.cuts(of(1_000)));
        assert!(!untimed.waits(out(2), PACE_WAIT_MOST));
    }

    /// A buffer is a long one from its first part of dispatches of [`PART_LONG`] to its end, its
    /// encoders' mean that of its parts of dispatches but the longest, which says nothing of the
    /// others; a part of other work of any length does not make it one.
    #[test]
    fn a_part_of_dispatches_that_ran_long_makes_its_buffer_a_long_one() {
        let ms = Duration::from_millis;
        let counted = || reims_vgpu_vulkan::answer::counted(LONG_BUFFERS);
        let before = counted();
        let parts = Arc::new(Parts::on(Arc::new(QueueRate::default())));
        let part = |part, gpu| parts.part_handler((), Some((part, AT)))(completed(Some(gpu)));
        part(by_walk(ms(1)), PART_LONG * 10);
        part(
            of_threads(ms(1), 1_000),
            PART_LONG - Duration::from_nanos(1),
        );
        assert_eq!(parts.pace().long, None);
        part(of_threads(ms(1), 1_000), PART_LONG);
        let short = PART_LONG.as_nanos() as f64 - 1.0;
        assert_eq!(parts.pace().long, Some(short));
        part(of_threads(ms(1), 1_000), Duration::from_nanos(1));
        assert_eq!(parts.pace().long, Some((short + 1.0) / 2.0));
        part(of_threads(ms(1), 1_000), PART_LONG * 2);
        let mean = (short + 1.0 + PART_LONG.as_nanos() as f64) / 3.0;
        assert_eq!(parts.pace().long, Some(mean), "the longest is another");
        assert_eq!(counted() - before, 1, "the buffer, not its parts");
        let next = Arc::new(Parts::on(Arc::clone(&parts.rate)));
        assert_eq!(next.pace().long, None, "its queue's next starts anew");
        let see = |gpu| {
            next.part_handler((), Some((of_threads(ms(1), 1_000), AT)))(completed(Some(gpu)));
        };
        see(PART_LONG);
        assert_eq!(
            next.pace().long,
            Some(0.0),
            "nothing says what its others take"
        );
    }

    /// A thread's GPU time is measured by the parts of dispatches alone, by what each ran on the
    /// GPU, once they add up to [`THREADS_GPU_LEAST`] or are [`THREADS_PARTS_LEAST`]: a first part
    /// of 0.1 ms says nothing of the next. It is the device's, so a queue made later starts from
    /// it.
    #[test]
    fn a_thread_s_gpu_time_is_measured_by_more_than_a_short_part() {
        let (ms, us) = (Duration::from_millis, Duration::from_micros);
        let device = Arc::new(ThreadRate::default());
        let parts = Arc::new(Parts::on(Arc::new(QueueRate::of(Arc::clone(&device)))));
        let see = |part: Part, gpu| parts.part_handler((), Some((part, AT)))(completed(Some(gpu)));
        see(of_threads(us(1_000), 262_144), us(100));
        assert_eq!(parts.pace().thread, None, "0.1 ms says nothing");
        see(by_walk(us(250)), ms(50));
        assert_eq!(parts.pace().thread, None, "other work says nothing");
        see(of_threads(us(250), 1_000_000), ms(48));
        // From 0.38 ns three quarters of the way, in ratio, to 48.
        let rate = parts.pace().thread.expect("a rate");
        assert!((14.0..15.0).contains(&rate), "{rate}");
        let next = QueueRate::of(Arc::clone(&device));
        assert_eq!(next.pace().thread, Some(rate), "another queue's");

        let fast = ThreadRate::default();
        for n in 0..THREADS_PARTS_LEAST {
            assert_eq!(fast.get(), None, "{n} parts of 1 us");
            fast.note(1_000, us(1));
        }
        assert!(fast.get().is_some_and(|ns| (0.99..1.01).contains(&ns)));
    }

    /// Parts whose GPU times start and end at once are short ones: they measure a thread too, so
    /// the parts after them are cut by [`PART_WALK_MOST`] and not each [`SPLIT_AFTER`].
    #[test]
    fn parts_of_no_gpu_time_measure_a_short_thread() {
        let device = Arc::new(ThreadRate::default());
        let parts = Arc::new(Parts::on(Arc::new(QueueRate::of(device))));
        for _ in 0..THREADS_PARTS_LEAST {
            let part = of_threads(SPLIT_AFTER, 10_000);
            parts.part_handler((), Some((part, AT)))(completed(Some(Duration::ZERO)));
        }
        let pace = parts.pace();
        let ns = pace.thread.expect("a rate");
        assert!((0.09..0.11).contains(&ns), "1 us for 10,000: {ns}");
        assert!(!pace.cuts(of_threads(PART_WALK_MOST / 2, 40_000)));
        assert!(pace.cuts(of_threads(PART_WALK_MOST, 80_000)));
    }

    /// The rate forgets what ran before: after 100,000 parts of threads that take a hundredth, it
    /// is at four fifths of the dear ones' within two parts of 64 ms, and back within a quarter of
    /// the cheap ones' within 48 parts of 1 ms.
    #[test]
    fn a_thread_s_gpu_time_follows_the_last_parts() {
        let ms = Duration::from_millis;
        let device = ThreadRate::default();
        // 0.2 ns a thread, then 20.
        let cheap = || device.note(5_000_000, ms(1));
        let dear = || device.note(3_200_000, ms(64));
        (0..100_000).for_each(|_| cheap());
        let rate = device.get().expect("a rate");
        assert!((0.19..0.21).contains(&rate), "{rate}");
        (0..2).for_each(|_| dear());
        let rate = device.get().expect("a rate");
        assert!((16.0..20.0).contains(&rate), "{rate}");
        (0..48).for_each(|_| cheap());
        let rate = device.get().expect("a rate");
        assert!((0.2..0.25).contains(&rate), "{rate}");
    }

    /// What a part's walk counts: the threads of `dispatchThreads` and of `dispatchThreadgroups`,
    /// and none once it holds an op that says no thread count, or other work.
    #[test]
    fn a_part_s_threads_are_its_dispatches() {
        use reims_vgpu_graphics::ops::compute::RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS_INDIRECT;
        use zerocopy::IntoBytes as _;
        let [threads_width, threads_height, threads_depth] = [8, 4, 2];
        let threads = RgfxComputeOpDispatchThreads {
            grid_width: 100,
            grid_height: 10,
            grid_depth: 1,
            threads_width,
            threads_height,
            threads_depth,
        };
        let groups = RgfxComputeOpDispatchThreadgroups {
            threadgroups_width: 3,
            threadgroups_height: 2,
            threadgroups_depth: 1,
            threads_width,
            threads_height,
            threads_depth,
        };
        let mut work = Work::default();
        assert_eq!(work.threads(), None, "no dispatch");
        work.dispatch(RGFX_OP_COMPUTE_DISPATCH_THREADS, threads.as_bytes());
        assert_eq!(work.threads(), Some(1_000));
        work.dispatch(RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, groups.as_bytes());
        assert_eq!(work.threads(), Some(1_000 + 6 * 64));
        let mut indirect = work;
        indirect.dispatch(RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS_INDIRECT, &[]);
        assert_eq!(indirect.threads(), None);
        work.other();
        assert_eq!(work.threads(), None);
    }

    /// A wait's bound runs from its begin, then from the last of its parts seen complete
    /// ([`PACE_WAIT_MOST`]).
    #[test]
    fn a_wait_s_bound_runs_from_its_last_part_seen_complete() {
        let at = |ms: u64| MonoTime::from_nanos(ms * 1_000_000);
        let ms = Duration::from_millis;
        let mut progress = Progress::from(at(1_000));
        assert_eq!(
            progress.since(3, at(1_000)),
            ms(0),
            "the count it began with"
        );
        assert_eq!(progress.since(3, at(1_400)), ms(400));
        assert_eq!(progress.since(4, at(1_450)), ms(0), "a part seen complete");
        assert_eq!(progress.since(4, at(1_900)), ms(450));
        assert_eq!(progress.since(4, at(3_450)), PACE_WAIT_MOST);
    }

    /// A walk whose parts' estimate says they are close to the GPU waits while the oldest of them
    /// out was committed [`PACE_AHEAD`] ago or more, and goes on as it is seen complete.
    #[test]
    fn a_walk_waits_while_its_oldest_part_out_is_a_refresh_old() {
        let ms = Duration::from_millis;
        let rate = Arc::new(QueueRate::default());
        rate.set(0.1);
        let parts = Arc::new(Parts::on(rate));
        let first = parts.part_handler((), Some((by_walk(ms(1)), AT)));
        let _second = parts.part_handler((), Some((by_walk(ms(1)), AT)));
        let young = || AT.saturating_add(ms(15));
        assert!(
            parts.wait_ahead(young, |_| false),
            "0.2 ms ahead, 15 ms old"
        );
        let (went, looks) = (AtomicBool::new(false), AtomicU64::new(0));
        // Counts its looks, each before a slice of the wait, and never ends it.
        let over = |_: u64| {
            looks.fetch_add(1, Ordering::SeqCst);
            false
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(parts.wait_ahead(|| AT.saturating_add(PACE_AHEAD), over));
                went.store(true, Ordering::Release);
            });
            let waits = crate::graphics::tests::eventually(|| looks.load(Ordering::SeqCst) > 0);
            assert!(waits, "never waited with its oldest 16 ms old");
            assert!(
                !went.load(Ordering::Acquire),
                "went on with its oldest 16 ms old"
            );
            first(CompletedInfo {
                status: CommandBufferStatus::COMPLETED,
                error: None,
                gpu_times_ns: Some((0, 100_000)),
                submitted_ns: None,
            });
        });
        assert!(went.load(Ordering::Acquire));
    }

    /// A walk's wait for its parts ends as a part's completion leaves them close enough to the
    /// GPU, and at once where `over`, handed how many were seen complete, says so or a part
    /// failed.
    #[test]
    fn a_walk_s_wait_for_its_parts_ends_at_a_completion_its_end_or_a_failure() {
        let ms = Duration::from_millis;
        let rate = Arc::new(QueueRate::default());
        rate.set(10.0);
        let parts = Arc::new(Parts::on(rate));
        let first = parts.part_handler((), Some((by_walk(ms(1)), AT)));
        let _second = parts.part_handler((), Some((by_walk(ms(1)), AT)));
        // 20 ms ahead: waits until the first part is seen complete.
        let (went, looks) = (AtomicBool::new(false), AtomicU64::new(0));
        // Counts its looks, each before a slice of the wait, and never ends it.
        let over = |_: u64| {
            looks.fetch_add(1, Ordering::SeqCst);
            false
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(parts.wait_ahead(|| AT, over));
                went.store(true, Ordering::Release);
            });
            let waits = crate::graphics::tests::eventually(|| looks.load(Ordering::SeqCst) > 0);
            assert!(waits, "never waited 20 ms ahead");
            assert!(!went.load(Ordering::Acquire), "went on 20 ms ahead");
            first(CompletedInfo {
                status: CommandBufferStatus::COMPLETED,
                error: None,
                gpu_times_ns: Some((0, 10_000_000)),
                submitted_ns: None,
            });
        });
        assert!(went.load(Ordering::Acquire));
        let _third = parts.part_handler((), Some((by_walk(ms(2)), AT)));
        assert!(
            !parts.wait_ahead(|| AT, |completed| completed == 1),
            "ended by `over`, handed the one part seen complete"
        );
        let failed = parts.part_handler((), Some((by_walk(ms(1)), AT)));
        failed(CompletedInfo {
            status: CommandBufferStatus::ERROR,
            error: Some(error(3)),
            gpu_times_ns: None,
            submitted_ns: None,
        });
        assert!(!parts.wait_ahead(|| AT, |_| false), "a part failed");
    }
}
