//! Runtime primitives: serial queues, named threads, autorelease pools and holders
//! (architecture 7).

pub mod block_env;
pub mod held;
pub mod pool;
pub mod queue;
pub mod thread;

pub use block_env::BlockEnv;
pub use held::{Held, Hold};
pub use pool::Pool;
pub use queue::{Executor, Job, SerialQueue};
pub use thread::{
    DRIVER_STACK, enter_ours, is_our_thread, on_driver_stack, spawn_driver, spawn_named, stay_ours,
};
