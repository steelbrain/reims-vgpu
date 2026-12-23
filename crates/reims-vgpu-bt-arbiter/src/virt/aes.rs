//! AES-128's encryption of one block (FIPS 197), for the virtual controller's LE Encrypt and its
//! peers' pairings, of tests alone: it is slow, and takes no care of its timing.

/// A key or a block, least significant byte first, as HCI and the security manager carry them.
pub type Block = [u8; 16];

/// `text` encrypted with `key`.
pub fn encrypt(key: &Block, text: &Block) -> Block {
    let (mut key, mut state) = (*key, *text);
    key.reverse();
    state.reverse();
    mix(&mut state, &key);
    let mut constant = 1;
    for round in 1..=10 {
        key = next(key, constant);
        constant = twice(constant);
        // The bytes' substitution, with the rows' shift: a column's byte r comes from r columns on.
        let from = state;
        state = std::array::from_fn(|i| {
            substitute(at(&from, i.wrapping_add((i & 3).wrapping_mul(4)) & 15))
        });
        if round < 10 {
            let from = state;
            state = std::array::from_fn(|i| {
                let [a, b, c, d] =
                    [0, 1, 2, 3].map(|n| at(&from, (i & 12) | (i.wrapping_add(n) & 3)));
                twice(a) ^ twice(b) ^ b ^ c ^ d
            });
        }
        mix(&mut state, &key);
    }
    state.reverse();
    state
}

/// The round key after `key`.
fn next(mut key: Block, constant: u8) -> Block {
    let mut last = [13, 14, 15, 12].map(|i| substitute(at(&key, i)));
    if let Some(first) = last.first_mut() {
        *first ^= constant;
    }
    for word in key.as_chunks_mut::<4>().0 {
        for (k, l) in word.iter_mut().zip(&mut last) {
            *k ^= *l;
            *l = *k;
        }
    }
    key
}

/// Byte `i` of `block`.
fn at(block: &Block, i: usize) -> u8 {
    block.get(i).copied().unwrap_or(0)
}

/// `with` added to `state`.
fn mix(state: &mut Block, with: &Block) {
    for (s, w) in state.iter_mut().zip(with) {
        *s ^= w;
    }
}

/// `x` times 2 in the cipher's field.
fn twice(x: u8) -> u8 {
    (x << 1) ^ if x & 0x80 == 0 { 0 } else { 0x1b }
}

/// `a` times `b` in the cipher's field.
fn times(mut a: u8, b: u8) -> u8 {
    let mut out = 0;
    for bit in 0..8 {
        if b & (1 << bit) != 0 {
            out ^= a;
        }
        a = twice(a);
    }
    out
}

/// A byte's substitution: its inverse, which is its 254th power, then the affine map.
fn substitute(x: u8) -> u8 {
    let inverse = (0..254).fold(1, |power, _| times(power, x));
    (1..5).fold(inverse ^ 0x63, |out, n| out ^ inverse.rotate_left(n))
}

/// FIPS 197, appendix C.1.
#[test]
fn it_encrypts_the_standards_example() {
    let key: Block = std::array::from_fn(|i| 15 - u8::try_from(i).unwrap());
    let text: Block = std::array::from_fn(|i| (15 - u8::try_from(i).unwrap()) * 0x11);
    let want = 0x69c4_e0d8_6a7b_0430_d8cd_b780_70b4_c55a_u128;
    assert_eq!(u128::from_le_bytes(encrypt(&key, &text)), want);
}
