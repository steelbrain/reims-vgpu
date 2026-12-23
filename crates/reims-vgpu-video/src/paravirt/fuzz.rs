//! The guest's messages under seeded fuzzing: a create and a frame in fragments, written as the
//! guest writes them, whose property list, format description, sample buffer and parameters are
//! mutated each where it lies, so that a hostile length, count, offset or object number meets the
//! reader it is for. Each reader answers a value or a [`WireError`](super::WireError), within the
//! bounds the readers hold a list to ([`plist::MAX_VALUES`], [`plist::MAX_BYTES`]).

use std::time::Duration;

use super::image_description::{ImageDescription, tests::hand_written};
use super::message::tests::{KEY, fragment};
use super::message::{GuestUuid, MediaTime, Message, MessageFlags, MessageWriter, ValueType};
use super::names;
use super::plist::{self, Value};
use super::sample_buffer::{SampleBuffer, tests::one_sample};
use crate::codec::fuzz_support::{Rng, Target, long, maybe_mutate, quick};
use crate::core::fourcc::FourCc;

/// What a list at its bounds takes at once: 16 MiB of UTF-16 read into units, a string of up to
/// 24 MiB made of them, and 65,536 values and their keys.
const MESSAGES: Target = Target::new("vt-messages")
    .input_time(Duration::from_secs(1))
    .input_bytes(64 << 20);

#[test]
fn messages() {
    quick(&MESSAGES, 6000, case);
}

#[test]
#[ignore = "long: RVGV_FUZZ_CASES, RVGV_FUZZ_SECONDS, RVGV_FUZZ_SEED"]
fn messages_long() {
    long(&MESSAGES, case);
}

/// One guest's messages: each part is read whole first, so that what is mutated is what the
/// reader takes, then mutated, read alone, and carried on in the message.
fn case(rng: &mut Rng) {
    let value = Value::Dictionary(vec![
        ("a value".to_owned(), some_value(rng, 0)),
        ("another".to_owned(), some_value(rng, 0)),
    ]);
    let mut list = plist::encode(&value);
    plist::decode(&list).unwrap();
    spoil_trailer(rng, &mut list);
    maybe_mutate(rng, &mut list, &[], 4);
    let _ = plist::decode(&list);

    let mut description = hand_written(b"avc1", 64, 48, &list);
    ImageDescription::parse(&description).unwrap();
    maybe_mutate(rng, &mut description, &list, 4);
    let _ = ImageDescription::parse(&description);

    let mut sample = one_sample(&rng.some_bytes(64), Some(&list), rng.bool());
    SampleBuffer::parse(&sample).unwrap();
    maybe_mutate(rng, &mut sample, &list, 4);
    let _ = SampleBuffer::parse(&sample);

    let limit = rng.range(100, 400) as usize;
    for mut message in [create(&value, &description), fragment(&sample, limit)] {
        Message::parse(&message).unwrap();
        maybe_mutate(rng, &mut message, &sample, 4);
        read(&message);
    }
}

/// A create with a parameter of each type, `value` its lists' and `description` its format's.
fn create(value: &Value, description: &[u8]) -> Vec<u8> {
    let uuid = GuestUuid([0x11; 16]);
    let expects = MessageFlags::GUEST_EXPECTS_REPLY;
    let mut create = MessageWriter::new(FourCc::new(*b"+dec"), expects, Some(uuid), 7);
    create
        .s32(names::CODEC, i32::from_be_bytes(*b"avc1"))
        .u32(names::VERSION, 6)
        .s64(names::FRAME, 9)
        .time(KEY, MediaTime::INVALID)
        .i32_pair(names::TILE_SOURCE_SIZE, ValueType::Size, (64, 48))
        .uuid(names::PIXEL_BUFFER_UUID, uuid)
        .uuid_array(names::PIXEL_BUFFER_UUIDS, &[uuid; 3])
        .property_list(names::PROPERTIES, Some(value))
        .image_description(names::FORMAT_DESCRIPTION, description);
    create.finish()
}

/// Reads every parameter [`create`] and `fragment` write, as each type there is.
fn read(bytes: &[u8]) {
    let Ok(message) = Message::parse(bytes) else {
        return;
    };
    for key in [
        KEY,
        names::CODEC,
        names::VERSION,
        names::FRAME,
        names::TILE_SOURCE_SIZE,
        names::PIXEL_BUFFER_UUID,
        names::PIXEL_BUFFER_UUIDS,
        names::PROPERTIES,
        names::FORMAT_DESCRIPTION,
    ] {
        let _ = (message.u32(key), message.s32(key), message.s64(key));
        let _ = (message.time(key), message.data(key));
        let _ = message.i32_pair(key, ValueType::Size);
        let _ = (message.uuid(key), message.uuid_array(key));
        let _ = message.property_list(key);
        if let Ok(Some(description)) = message.image_description(key) {
            let _ = ImageDescription::parse(description);
        }
        if let Ok(Some(sample)) = message.sample_buffer(key) {
            let _ = SampleBuffer::parse(&sample);
        }
    }
}

/// A value of any kind, its containers three deep at most.
fn some_value(rng: &mut Rng, depth: u32) -> Value {
    match rng.below(if depth < 3 { 9 } else { 7 }) {
        0 => Value::Boolean(rng.bool()),
        1 => Value::Integer(rng.interesting_u64().cast_signed()),
        2 => Value::Real(f64::from(rng.interesting_i32())),
        3 => Value::Date(f64::from(rng.interesting_i32())),
        4 => Value::Data(rng.some_bytes(400)),
        5 => Value::String("a string of ASCII".to_owned()),
        6 => Value::String("a string of \u{1d11e}".to_owned()),
        7 => Value::Array(
            (0..rng.count(40))
                .map(|_| some_value(rng, depth + 1))
                .collect(),
        ),
        _ => Value::Dictionary(
            (0..rng.count(40))
                .map(|n| (n.to_string(), some_value(rng, depth + 1)))
                .collect(),
        ),
    }
}

/// Sets, five times in nine, one field of the trailer `list` ends with to a hostile value: the
/// offsets' or the references' width, the object count, the top object's number or where the
/// offset table lies.
fn spoil_trailer(rng: &mut Rng, list: &mut [u8]) {
    let trailer = list.len() - 32;
    match rng.below(9) {
        width @ 0..=1 => list[trailer + 6 + width] = rng.interesting_u32() as u8,
        field @ 2..=4 => {
            let hostile = if rng.bool() {
                rng.interesting_u64()
            } else {
                rng.below(list.len()) as u64
            };
            let at = trailer + 8 * (field - 1);
            list[at..at + 8].copy_from_slice(&hostile.to_be_bytes());
        }
        _ => {}
    }
}
