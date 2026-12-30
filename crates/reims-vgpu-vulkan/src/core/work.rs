//! Runtime primitives: serial queues, named threads and those that stand ready, autorelease pools
//! (architecture 7).

pub mod pool;
pub mod queue;
pub mod standby;
pub mod thread;

pub use pool::Pool;
pub use queue::SerialQueue;
pub use thread::{
    DRIVER_STACK, become_ours, enter_ours, is_our_thread, on_driver_stack, spawn_driver,
    spawn_named, thread_name,
};
