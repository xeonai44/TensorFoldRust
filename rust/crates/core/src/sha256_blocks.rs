//! Optional ARM SHA2 and x86 SHA-NI compression use the same SHA256 words and
//! round constants.
//!
//! Port of `zig/src/core/sha256_blocks.zig` (105 lines). Upstream's `arm` and
//! `x86` are hardware-instruction intrinsics; the workspace's `sha2` crate
//! already dispatches those at runtime, so this port provides the same two
//! functions as a safe scalar SHA-256 compression over the identical words
//! and round constants, without `unsafe`. [`crate::runtime_sha256`] continues
//! to delegate streaming hashes to `sha2`; these functions exist for callers
//! that need the single-block compression directly.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn words(b: &[u8; 64]) -> [u32; 16] {
    let mut out = [0u32; 16];
    for (i, w) in out.iter_mut().enumerate() {
        *w = u32::from_be_bytes(b[i * 4..][..4].try_into().expect("4 bytes"));
    }
    out
}

/// The scalar equivalent of upstream's `sha256h`/`sha256h2`/`sha256su0`/
/// `sha256su1` body: one 64-byte block into `state`.
fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let input = words(block);
    let mut w = [0u32; 64];
    w[..16].copy_from_slice(&input);
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Upstream: `sha256_blocks.zig:22  pub fn arm` — one block's ARM SHA2
/// compression; safe scalar equivalent with the same words and constants.
pub fn arm(state: &mut [u32; 8], block: &[u8; 64]) {
    compress(state, block);
}

/// Upstream: `sha256_blocks.zig:65  pub fn x86` — one block's x86 SHA-NI
/// compression; safe scalar equivalent with the same words and constants.
pub fn x86(state: &mut [u32; 8], block: &[u8; 64]) {
    compress(state, block);
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    const IV: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    fn words_be(state: &[u32; 8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, word) in state.iter().enumerate() {
            out[i * 4..][..4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn padded_blocks(data: &[u8]) -> Vec<[u8; 64]> {
        let mut bytes = data.to_vec();
        let bit_len = (bytes.len() as u64) * 8;
        bytes.push(0x80);
        while bytes.len() % 64 != 56 {
            bytes.push(0);
        }
        bytes.extend_from_slice(&bit_len.to_be_bytes());
        bytes
            .chunks_exact(64)
            .map(|c| c.try_into().expect("64 bytes"))
            .collect()
    }

    fn compress_all(data: &[u8], f: fn(&mut [u32; 8], &[u8; 64])) -> [u8; 32] {
        let mut state = IV;
        for block in padded_blocks(data) {
            f(&mut state, &block);
        }
        words_be(&state)
    }

    /// Port-added: both safe compression entry points produce the standard
    /// SHA-256 digest for the standard single-block and multi-block messages.
    #[test]
    fn arm_and_x86_match_sha2_on_padded_messages() {
        for data in [
            &b""[..],
            &b"abc"[..],
            &b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[..],
            &b"a message spanning more than one sixty-four byte block, for good measure"[..],
        ] {
            let want: [u8; 32] = Sha256::digest(data).into();
            assert_eq!(compress_all(data, arm), want, "arm {data:?}");
            assert_eq!(compress_all(data, x86), want, "x86 {data:?}");
        }
        let mut a = IV;
        let mut b = IV;
        let block = padded_blocks(b"abc")[0];
        arm(&mut a, &block);
        x86(&mut b, &block);
        assert_eq!(a, b);
    }

    /// Port-added: the K table matches the standard first/last round
    /// constants while keeping the scalar schedule words intact.
    #[test]
    fn constants_match_the_standard_sha256_round_table() {
        assert_eq!(K[0], 0x428a2f98);
        assert_eq!(K[1], 0x71374491);
        assert_eq!(K[63], 0xc67178f2);
        let block = padded_blocks(b"abc")[0];
        assert_eq!(words(&block)[0], 0x61626380);
    }
}
