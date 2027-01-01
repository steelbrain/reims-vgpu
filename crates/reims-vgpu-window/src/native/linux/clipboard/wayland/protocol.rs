//! libwayland-client interface tables. Version 1 of both protocols has the same
//! clipboard messages. The ext version also supplies primary selection offers.

use std::ffi::CStr;
use std::ptr;

use super::super::super::feedback::{Interface, Message, NO_TYPES, Table};

const fn message(name: &CStr, signature: &CStr, types: &[*const Interface]) -> Message {
    Message {
        name: name.as_ptr(),
        signature: signature.as_ptr(),
        types: types.as_ptr(),
    }
}

const fn interface(name: &CStr, methods: &[Message], events: &[Message]) -> Interface {
    Interface {
        name: name.as_ptr(),
        version: 1,
        method_count: methods.len() as i32,
        methods: methods.as_ptr(),
        event_count: events.len() as i32,
        events: events.as_ptr(),
    }
}

const DESTROY: Message = message(c"destroy", c"", &NO_TYPES.0);

static SOURCE_METHODS: Table<[Message; 2]> = Table([message(c"offer", c"s", &NO_TYPES.0), DESTROY]);
static SOURCE_EVENTS: Table<[Message; 2]> = Table([
    message(c"send", c"sh", &NO_TYPES.0),
    message(c"cancelled", c"", &NO_TYPES.0),
]);
static OFFER_METHODS: Table<[Message; 2]> =
    Table([message(c"receive", c"sh", &NO_TYPES.0), DESTROY]);
static OFFER_EVENTS: Table<[Message; 1]> = Table([message(c"offer", c"s", &NO_TYPES.0)]);

macro_rules! protocol {
    ($module:ident, $manager:literal, $device:literal, $source:literal, $offer:literal,
     $methods:literal, $events:literal) => {
        pub(super) mod $module {
            use super::*;

            pub(in super::super) const NAME: &CStr = $manager;
            pub(in super::super) static MANAGER: Table<Interface> =
                Table(interface(NAME, &MANAGER_METHODS.0, &[]));
            pub(in super::super) static SOURCE: Table<Interface> =
                Table(interface($source, &SOURCE_METHODS.0, &SOURCE_EVENTS.0));
            pub(in super::super) static DEVICE: Table<Interface> = Table(Interface {
                method_count: $methods,
                event_count: $events,
                ..interface($device, &DEVICE_METHODS.0, &DEVICE_EVENTS.0)
            });
            static OFFER: Table<Interface> =
                Table(interface($offer, &OFFER_METHODS.0, &OFFER_EVENTS.0));
            static NEW_SOURCE: Table<[*const Interface; 1]> = Table([&raw const SOURCE.0]);
            static NEW_DEVICE: Table<[*const Interface; 2]> =
                Table([&raw const DEVICE.0, ptr::null()]);
            static NEW_OFFER: Table<[*const Interface; 1]> = Table([&raw const OFFER.0]);

            static MANAGER_METHODS: Table<[Message; 3]> = Table([
                message(c"create_data_source", c"n", &NEW_SOURCE.0),
                message(c"get_data_device", c"no", &NEW_DEVICE.0),
                DESTROY,
            ]);
            static DEVICE_METHODS: Table<[Message; 3]> = Table([
                message(c"set_selection", c"?o", &NEW_SOURCE.0),
                DESTROY,
                message(c"set_primary_selection", c"?o", &NEW_SOURCE.0),
            ]);
            static DEVICE_EVENTS: Table<[Message; 4]> = Table([
                message(c"data_offer", c"n", &NEW_OFFER.0),
                message(c"selection", c"?o", &NEW_OFFER.0),
                message(c"finished", c"", &NO_TYPES.0),
                message(c"primary_selection", c"?o", &NEW_OFFER.0),
            ]);
        }
    };
}

protocol!(
    ext,
    c"ext_data_control_manager_v1",
    c"ext_data_control_device_v1",
    c"ext_data_control_source_v1",
    c"ext_data_control_offer_v1",
    3,
    4
);
protocol!(
    wlr,
    c"zwlr_data_control_manager_v1",
    c"zwlr_data_control_device_v1",
    c"zwlr_data_control_source_v1",
    c"zwlr_data_control_offer_v1",
    2,
    3
);
