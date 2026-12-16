//! LE connections' events, in the form each stack's LE event mask asks for.
//!
//! R's LE event mask is the union of both stacks' (volume 4, part E, 7.8.1), so R may send a
//! connection's event in a form one stack did not ask for: LE Enhanced Connection Complete v2
//! (subevent 0x29), v1 (0x0a), or LE Connection Complete (0x01). The arbiter gives each stack
//! the highest form its own mask allows, at most the one R sent, and any other LE event only
//! where the stack's mask has its bit.

use crate::hci::{Command, u8_at};

/// LE Connection Complete.
pub const LEGACY: u8 = 0x01;
/// LE Enhanced Connection Complete v1.
pub const ENHANCED: u8 = 0x0a;
/// LE Enhanced Connection Complete v2, which names the advertising set.
pub const V2: u8 = 0x29;

/// The LE event mask after a reset: bits 0 to 4 (7.8.1).
pub const DEFAULT_MASK: u64 = 0x1f;

/// The offset of a connection event's role: 0x00 central, 0x01 peripheral.
pub const ROLE_AT: usize = 4;
/// The offset of v2's advertising handle.
pub const SET_AT: usize = 31;

/// Whether `subevent` is a connection's completion, in any form.
pub fn completion(subevent: u8) -> bool {
    matches!(subevent, LEGACY | ENHANCED | V2)
}

/// Whether `mask` has `subevent`'s bit (bit n-1 for subevent n).
pub fn allows(mask: u64, subevent: u8) -> bool {
    let Some(bit) = u32::from(subevent).checked_sub(1) else {
        return false;
    };
    mask.checked_shr(bit).is_some_and(|m| m & 1 != 0)
}

/// The LE Meta event `params` (subevent first) as a stack with LE event mask `mask` takes it:
/// a connection's completion in the highest form the mask allows and R's form holds; any other
/// subevent as it is. None where the mask allows none of it.
pub fn for_mask(mask: u64, params: &[u8]) -> Option<Vec<u8>> {
    let subevent = u8_at(params, 0);
    if !completion(subevent) {
        return allows(mask, subevent).then(|| params.to_vec());
    }
    let order = [V2, ENHANCED, LEGACY];
    let from = order.iter().position(|&f| f == subevent)?;
    let to = order
        .iter()
        .skip(from)
        .copied()
        .find(|&f| allows(mask, f))?;
    Some(convert(params, to))
}

/// A connection's completion `params` in the form `to`, which holds no more than the form it
/// is in: v2 less its set and sync handles is v1; v1 less the two private addresses is the
/// legacy form, whose peer address type names only public or random.
fn convert(params: &[u8], to: u8) -> Vec<u8> {
    let take = |from: usize, to: usize| (from..to).map(|i| u8_at(params, i));
    match (u8_at(params, 0), to) {
        (V2, ENHANCED) => std::iter::once(ENHANCED).chain(take(1, 31)).collect(),
        (V2 | ENHANCED, LEGACY) => {
            let mut out: Vec<u8> = std::iter::once(LEGACY).chain(take(1, 12)).collect();
            if let Some(kind) = out.get_mut(5) {
                *kind &= 0x01;
            }
            out.extend(take(24, 31));
            out
        }
        _ => params.to_vec(),
    }
}

/// LE Create Connection.
pub const CREATE: u16 = 0x200d;
/// LE Extended Create Connection.
pub const EXT_CREATE: u16 = 0x2043;

/// A failed connection's completion with `status`, as a controller gives it for a create that
/// ended without a link (LE Create Connection Cancel's, volume 4, part E, 7.8.13): the v2 form,
/// its other fields zero and no set, which [`for_mask`] brings to the form a stack asks for.
pub fn failure(status: u8) -> Vec<u8> {
    let mut p = vec![V2, status];
    p.resize(SET_AT, 0);
    p.extend_from_slice(&[0xff, 0xff, 0xff]);
    p
}

/// The filter policy and own address type of a create: LE Create Connection's or LE Extended
/// Create Connection's.
pub fn policy_and_own(c: &Command) -> (u8, u8) {
    if c.opcode == EXT_CREATE {
        (u8_at(&c.params, 0), u8_at(&c.params, 1))
    } else {
        (u8_at(&c.params, 4), u8_at(&c.params, 12))
    }
}

/// A stack's create `c` in the family R takes: LE Extended Create Connection on R with LE
/// extended advertising, which takes no legacy command after the arbiter's init read its sets
/// (3.1.1), and LE Create Connection on R without; its own address type `own` where given.
/// The legacy command's one set of scan and connection parameters is the extended one's 1M
/// PHY's, and the extended one's first PHY's the legacy one's.
pub fn create_on_r(extended: bool, c: &Command, own: Option<u8>) -> Command {
    let p = &c.params;
    let take = |from: usize, to: usize| (from..to).map(|i| u8_at(p, i));
    let (opcode, mut params, own_at): (u16, Vec<u8>, usize) = match (extended, c.opcode) {
        (true, EXT_CREATE) | (false, CREATE) => {
            let own_at = if c.opcode == EXT_CREATE { 1 } else { 12 };
            (c.opcode, p.clone(), own_at)
        }
        (true, _) => {
            // Policy, own type, peer type, peer, the 1M PHY alone, then its scan interval and
            // window, and the connection's six parameters.
            let mut out: Vec<u8> = vec![u8_at(p, 4), u8_at(p, 12), u8_at(p, 5)];
            out.extend(take(6, 12));
            out.push(0x01);
            out.extend(take(0, 4));
            out.extend(take(13, 25));
            (EXT_CREATE, out, 1)
        }
        (false, _) => {
            // The first PHY's scan interval and window, policy, peer type, peer, own type, and
            // its connection parameters.
            let mut out: Vec<u8> = take(10, 14).collect();
            out.extend([u8_at(p, 0), u8_at(p, 2)]);
            out.extend(take(3, 9));
            out.push(u8_at(p, 1));
            out.extend(take(14, 26));
            (CREATE, out, 12)
        }
    };
    if let Some(own) = own
        && let Some(at) = params.get_mut(own_at)
    {
        *at = own;
    }
    Command { opcode, params }
}

#[cfg(test)]
mod tests;
