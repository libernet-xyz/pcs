// SHA-256 (FIPS 180-4) and the proof-of-work hash of the SHA2 hash backend.

// The SHA-256 initial state.
const INITIAL_STATE = array<u32, 8>(
  0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
);

fn rotate_right(x: u32, n: u32) -> u32 {
  return (x >> n) | (x << (32u - n));
}

fn big_sigma0(x: u32) -> u32 {
  return rotate_right(x, 2u) ^ rotate_right(x, 13u) ^ rotate_right(x, 22u);
}

fn big_sigma1(x: u32) -> u32 {
  return rotate_right(x, 6u) ^ rotate_right(x, 11u) ^ rotate_right(x, 25u);
}

fn small_sigma0(x: u32) -> u32 {
  return rotate_right(x, 7u) ^ rotate_right(x, 18u) ^ (x >> 3u);
}

fn small_sigma1(x: u32) -> u32 {
  return rotate_right(x, 17u) ^ rotate_right(x, 19u) ^ (x >> 10u);
}

fn choose(x: u32, y: u32, z: u32) -> u32 {
  return (x & y) ^ (~x & z);
}

fn majority(x: u32, y: u32, z: u32) -> u32 {
  return (x & y) ^ (x & z) ^ (y & z);
}

// Compresses a 64-byte block, given as sixteen big-endian 32-bit integers, into a SHA-256 state.
//
// The rounds are unrolled and use scalar variables, because GPUs are slow at indexing local arrays
// with loop variables. `a`..`h` rotate their roles from round to round instead of being copied.
fn compress(state: array<u32, 8>, block: array<u32, 16>) -> array<u32, 8> {
  let w0 = block[0];
  let w1 = block[1];
  let w2 = block[2];
  let w3 = block[3];
  let w4 = block[4];
  let w5 = block[5];
  let w6 = block[6];
  let w7 = block[7];
  let w8 = block[8];
  let w9 = block[9];
  let w10 = block[10];
  let w11 = block[11];
  let w12 = block[12];
  let w13 = block[13];
  let w14 = block[14];
  let w15 = block[15];
  let w16 = small_sigma1(w14) + w9 + small_sigma0(w1) + w0;
  let w17 = small_sigma1(w15) + w10 + small_sigma0(w2) + w1;
  let w18 = small_sigma1(w16) + w11 + small_sigma0(w3) + w2;
  let w19 = small_sigma1(w17) + w12 + small_sigma0(w4) + w3;
  let w20 = small_sigma1(w18) + w13 + small_sigma0(w5) + w4;
  let w21 = small_sigma1(w19) + w14 + small_sigma0(w6) + w5;
  let w22 = small_sigma1(w20) + w15 + small_sigma0(w7) + w6;
  let w23 = small_sigma1(w21) + w16 + small_sigma0(w8) + w7;
  let w24 = small_sigma1(w22) + w17 + small_sigma0(w9) + w8;
  let w25 = small_sigma1(w23) + w18 + small_sigma0(w10) + w9;
  let w26 = small_sigma1(w24) + w19 + small_sigma0(w11) + w10;
  let w27 = small_sigma1(w25) + w20 + small_sigma0(w12) + w11;
  let w28 = small_sigma1(w26) + w21 + small_sigma0(w13) + w12;
  let w29 = small_sigma1(w27) + w22 + small_sigma0(w14) + w13;
  let w30 = small_sigma1(w28) + w23 + small_sigma0(w15) + w14;
  let w31 = small_sigma1(w29) + w24 + small_sigma0(w16) + w15;
  let w32 = small_sigma1(w30) + w25 + small_sigma0(w17) + w16;
  let w33 = small_sigma1(w31) + w26 + small_sigma0(w18) + w17;
  let w34 = small_sigma1(w32) + w27 + small_sigma0(w19) + w18;
  let w35 = small_sigma1(w33) + w28 + small_sigma0(w20) + w19;
  let w36 = small_sigma1(w34) + w29 + small_sigma0(w21) + w20;
  let w37 = small_sigma1(w35) + w30 + small_sigma0(w22) + w21;
  let w38 = small_sigma1(w36) + w31 + small_sigma0(w23) + w22;
  let w39 = small_sigma1(w37) + w32 + small_sigma0(w24) + w23;
  let w40 = small_sigma1(w38) + w33 + small_sigma0(w25) + w24;
  let w41 = small_sigma1(w39) + w34 + small_sigma0(w26) + w25;
  let w42 = small_sigma1(w40) + w35 + small_sigma0(w27) + w26;
  let w43 = small_sigma1(w41) + w36 + small_sigma0(w28) + w27;
  let w44 = small_sigma1(w42) + w37 + small_sigma0(w29) + w28;
  let w45 = small_sigma1(w43) + w38 + small_sigma0(w30) + w29;
  let w46 = small_sigma1(w44) + w39 + small_sigma0(w31) + w30;
  let w47 = small_sigma1(w45) + w40 + small_sigma0(w32) + w31;
  let w48 = small_sigma1(w46) + w41 + small_sigma0(w33) + w32;
  let w49 = small_sigma1(w47) + w42 + small_sigma0(w34) + w33;
  let w50 = small_sigma1(w48) + w43 + small_sigma0(w35) + w34;
  let w51 = small_sigma1(w49) + w44 + small_sigma0(w36) + w35;
  let w52 = small_sigma1(w50) + w45 + small_sigma0(w37) + w36;
  let w53 = small_sigma1(w51) + w46 + small_sigma0(w38) + w37;
  let w54 = small_sigma1(w52) + w47 + small_sigma0(w39) + w38;
  let w55 = small_sigma1(w53) + w48 + small_sigma0(w40) + w39;
  let w56 = small_sigma1(w54) + w49 + small_sigma0(w41) + w40;
  let w57 = small_sigma1(w55) + w50 + small_sigma0(w42) + w41;
  let w58 = small_sigma1(w56) + w51 + small_sigma0(w43) + w42;
  let w59 = small_sigma1(w57) + w52 + small_sigma0(w44) + w43;
  let w60 = small_sigma1(w58) + w53 + small_sigma0(w45) + w44;
  let w61 = small_sigma1(w59) + w54 + small_sigma0(w46) + w45;
  let w62 = small_sigma1(w60) + w55 + small_sigma0(w47) + w46;
  let w63 = small_sigma1(w61) + w56 + small_sigma0(w48) + w47;
  var a = state[0];
  var b = state[1];
  var c = state[2];
  var d = state[3];
  var e = state[4];
  var f = state[5];
  var g = state[6];
  var h = state[7];
  var t: u32;
  t = h + big_sigma1(e) + choose(e, f, g) + 0x428a2f98u + w0;
  d += t;
  h = t + big_sigma0(a) + majority(a, b, c);
  t = g + big_sigma1(d) + choose(d, e, f) + 0x71374491u + w1;
  c += t;
  g = t + big_sigma0(h) + majority(h, a, b);
  t = f + big_sigma1(c) + choose(c, d, e) + 0xb5c0fbcfu + w2;
  b += t;
  f = t + big_sigma0(g) + majority(g, h, a);
  t = e + big_sigma1(b) + choose(b, c, d) + 0xe9b5dba5u + w3;
  a += t;
  e = t + big_sigma0(f) + majority(f, g, h);
  t = d + big_sigma1(a) + choose(a, b, c) + 0x3956c25bu + w4;
  h += t;
  d = t + big_sigma0(e) + majority(e, f, g);
  t = c + big_sigma1(h) + choose(h, a, b) + 0x59f111f1u + w5;
  g += t;
  c = t + big_sigma0(d) + majority(d, e, f);
  t = b + big_sigma1(g) + choose(g, h, a) + 0x923f82a4u + w6;
  f += t;
  b = t + big_sigma0(c) + majority(c, d, e);
  t = a + big_sigma1(f) + choose(f, g, h) + 0xab1c5ed5u + w7;
  e += t;
  a = t + big_sigma0(b) + majority(b, c, d);
  t = h + big_sigma1(e) + choose(e, f, g) + 0xd807aa98u + w8;
  d += t;
  h = t + big_sigma0(a) + majority(a, b, c);
  t = g + big_sigma1(d) + choose(d, e, f) + 0x12835b01u + w9;
  c += t;
  g = t + big_sigma0(h) + majority(h, a, b);
  t = f + big_sigma1(c) + choose(c, d, e) + 0x243185beu + w10;
  b += t;
  f = t + big_sigma0(g) + majority(g, h, a);
  t = e + big_sigma1(b) + choose(b, c, d) + 0x550c7dc3u + w11;
  a += t;
  e = t + big_sigma0(f) + majority(f, g, h);
  t = d + big_sigma1(a) + choose(a, b, c) + 0x72be5d74u + w12;
  h += t;
  d = t + big_sigma0(e) + majority(e, f, g);
  t = c + big_sigma1(h) + choose(h, a, b) + 0x80deb1feu + w13;
  g += t;
  c = t + big_sigma0(d) + majority(d, e, f);
  t = b + big_sigma1(g) + choose(g, h, a) + 0x9bdc06a7u + w14;
  f += t;
  b = t + big_sigma0(c) + majority(c, d, e);
  t = a + big_sigma1(f) + choose(f, g, h) + 0xc19bf174u + w15;
  e += t;
  a = t + big_sigma0(b) + majority(b, c, d);
  t = h + big_sigma1(e) + choose(e, f, g) + 0xe49b69c1u + w16;
  d += t;
  h = t + big_sigma0(a) + majority(a, b, c);
  t = g + big_sigma1(d) + choose(d, e, f) + 0xefbe4786u + w17;
  c += t;
  g = t + big_sigma0(h) + majority(h, a, b);
  t = f + big_sigma1(c) + choose(c, d, e) + 0x0fc19dc6u + w18;
  b += t;
  f = t + big_sigma0(g) + majority(g, h, a);
  t = e + big_sigma1(b) + choose(b, c, d) + 0x240ca1ccu + w19;
  a += t;
  e = t + big_sigma0(f) + majority(f, g, h);
  t = d + big_sigma1(a) + choose(a, b, c) + 0x2de92c6fu + w20;
  h += t;
  d = t + big_sigma0(e) + majority(e, f, g);
  t = c + big_sigma1(h) + choose(h, a, b) + 0x4a7484aau + w21;
  g += t;
  c = t + big_sigma0(d) + majority(d, e, f);
  t = b + big_sigma1(g) + choose(g, h, a) + 0x5cb0a9dcu + w22;
  f += t;
  b = t + big_sigma0(c) + majority(c, d, e);
  t = a + big_sigma1(f) + choose(f, g, h) + 0x76f988dau + w23;
  e += t;
  a = t + big_sigma0(b) + majority(b, c, d);
  t = h + big_sigma1(e) + choose(e, f, g) + 0x983e5152u + w24;
  d += t;
  h = t + big_sigma0(a) + majority(a, b, c);
  t = g + big_sigma1(d) + choose(d, e, f) + 0xa831c66du + w25;
  c += t;
  g = t + big_sigma0(h) + majority(h, a, b);
  t = f + big_sigma1(c) + choose(c, d, e) + 0xb00327c8u + w26;
  b += t;
  f = t + big_sigma0(g) + majority(g, h, a);
  t = e + big_sigma1(b) + choose(b, c, d) + 0xbf597fc7u + w27;
  a += t;
  e = t + big_sigma0(f) + majority(f, g, h);
  t = d + big_sigma1(a) + choose(a, b, c) + 0xc6e00bf3u + w28;
  h += t;
  d = t + big_sigma0(e) + majority(e, f, g);
  t = c + big_sigma1(h) + choose(h, a, b) + 0xd5a79147u + w29;
  g += t;
  c = t + big_sigma0(d) + majority(d, e, f);
  t = b + big_sigma1(g) + choose(g, h, a) + 0x06ca6351u + w30;
  f += t;
  b = t + big_sigma0(c) + majority(c, d, e);
  t = a + big_sigma1(f) + choose(f, g, h) + 0x14292967u + w31;
  e += t;
  a = t + big_sigma0(b) + majority(b, c, d);
  t = h + big_sigma1(e) + choose(e, f, g) + 0x27b70a85u + w32;
  d += t;
  h = t + big_sigma0(a) + majority(a, b, c);
  t = g + big_sigma1(d) + choose(d, e, f) + 0x2e1b2138u + w33;
  c += t;
  g = t + big_sigma0(h) + majority(h, a, b);
  t = f + big_sigma1(c) + choose(c, d, e) + 0x4d2c6dfcu + w34;
  b += t;
  f = t + big_sigma0(g) + majority(g, h, a);
  t = e + big_sigma1(b) + choose(b, c, d) + 0x53380d13u + w35;
  a += t;
  e = t + big_sigma0(f) + majority(f, g, h);
  t = d + big_sigma1(a) + choose(a, b, c) + 0x650a7354u + w36;
  h += t;
  d = t + big_sigma0(e) + majority(e, f, g);
  t = c + big_sigma1(h) + choose(h, a, b) + 0x766a0abbu + w37;
  g += t;
  c = t + big_sigma0(d) + majority(d, e, f);
  t = b + big_sigma1(g) + choose(g, h, a) + 0x81c2c92eu + w38;
  f += t;
  b = t + big_sigma0(c) + majority(c, d, e);
  t = a + big_sigma1(f) + choose(f, g, h) + 0x92722c85u + w39;
  e += t;
  a = t + big_sigma0(b) + majority(b, c, d);
  t = h + big_sigma1(e) + choose(e, f, g) + 0xa2bfe8a1u + w40;
  d += t;
  h = t + big_sigma0(a) + majority(a, b, c);
  t = g + big_sigma1(d) + choose(d, e, f) + 0xa81a664bu + w41;
  c += t;
  g = t + big_sigma0(h) + majority(h, a, b);
  t = f + big_sigma1(c) + choose(c, d, e) + 0xc24b8b70u + w42;
  b += t;
  f = t + big_sigma0(g) + majority(g, h, a);
  t = e + big_sigma1(b) + choose(b, c, d) + 0xc76c51a3u + w43;
  a += t;
  e = t + big_sigma0(f) + majority(f, g, h);
  t = d + big_sigma1(a) + choose(a, b, c) + 0xd192e819u + w44;
  h += t;
  d = t + big_sigma0(e) + majority(e, f, g);
  t = c + big_sigma1(h) + choose(h, a, b) + 0xd6990624u + w45;
  g += t;
  c = t + big_sigma0(d) + majority(d, e, f);
  t = b + big_sigma1(g) + choose(g, h, a) + 0xf40e3585u + w46;
  f += t;
  b = t + big_sigma0(c) + majority(c, d, e);
  t = a + big_sigma1(f) + choose(f, g, h) + 0x106aa070u + w47;
  e += t;
  a = t + big_sigma0(b) + majority(b, c, d);
  t = h + big_sigma1(e) + choose(e, f, g) + 0x19a4c116u + w48;
  d += t;
  h = t + big_sigma0(a) + majority(a, b, c);
  t = g + big_sigma1(d) + choose(d, e, f) + 0x1e376c08u + w49;
  c += t;
  g = t + big_sigma0(h) + majority(h, a, b);
  t = f + big_sigma1(c) + choose(c, d, e) + 0x2748774cu + w50;
  b += t;
  f = t + big_sigma0(g) + majority(g, h, a);
  t = e + big_sigma1(b) + choose(b, c, d) + 0x34b0bcb5u + w51;
  a += t;
  e = t + big_sigma0(f) + majority(f, g, h);
  t = d + big_sigma1(a) + choose(a, b, c) + 0x391c0cb3u + w52;
  h += t;
  d = t + big_sigma0(e) + majority(e, f, g);
  t = c + big_sigma1(h) + choose(h, a, b) + 0x4ed8aa4au + w53;
  g += t;
  c = t + big_sigma0(d) + majority(d, e, f);
  t = b + big_sigma1(g) + choose(g, h, a) + 0x5b9cca4fu + w54;
  f += t;
  b = t + big_sigma0(c) + majority(c, d, e);
  t = a + big_sigma1(f) + choose(f, g, h) + 0x682e6ff3u + w55;
  e += t;
  a = t + big_sigma0(b) + majority(b, c, d);
  t = h + big_sigma1(e) + choose(e, f, g) + 0x748f82eeu + w56;
  d += t;
  h = t + big_sigma0(a) + majority(a, b, c);
  t = g + big_sigma1(d) + choose(d, e, f) + 0x78a5636fu + w57;
  c += t;
  g = t + big_sigma0(h) + majority(h, a, b);
  t = f + big_sigma1(c) + choose(c, d, e) + 0x84c87814u + w58;
  b += t;
  f = t + big_sigma0(g) + majority(g, h, a);
  t = e + big_sigma1(b) + choose(b, c, d) + 0x8cc70208u + w59;
  a += t;
  e = t + big_sigma0(f) + majority(f, g, h);
  t = d + big_sigma1(a) + choose(a, b, c) + 0x90befffau + w60;
  h += t;
  d = t + big_sigma0(e) + majority(e, f, g);
  t = c + big_sigma1(h) + choose(h, a, b) + 0xa4506cebu + w61;
  g += t;
  c = t + big_sigma0(d) + majority(d, e, f);
  t = b + big_sigma1(g) + choose(g, h, a) + 0xbef9a3f7u + w62;
  f += t;
  b = t + big_sigma0(c) + majority(c, d, e);
  t = a + big_sigma1(f) + choose(f, g, h) + 0xc67178f2u + w63;
  e += t;
  a = t + big_sigma0(b) + majority(b, c, d);
  return array<u32, 8>(
    state[0] + a, state[1] + b, state[2] + c, state[3] + d,
    state[4] + e, state[5] + f, state[6] + g, state[7] + h,
  );
}

// The proof-of-work message has 128 bytes, so SHA-256 compresses it in three blocks: `dst || 2`,
// `seed || nonce` and the padding block. The first block is the same for all nonces, so `prepare`
// compresses it only once, returning the resulting state followed by the seed.

// The padding block of a 128-byte message: a single 1 bit, zeros, and the length of the message in
// bits (1024).
const PADDING_BLOCK = array<u32, 16>(
  0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1024u,
);

fn prepare(dst: array<u32, 8>, seed: array<u32, 8>) -> array<u32, 16> {
  let state = compress(INITIAL_STATE, array<u32, 16>(
    dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7],
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 2u,
  ));
  return array<u32, 16>(
    state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
    seed[0], seed[1], seed[2], seed[3], seed[4], seed[5], seed[6], seed[7],
  );
}

fn proof_of_work_hash(prepared: array<u32, 16>, nonce_high: u32, nonce_low: u32) -> array<u32, 8> {
  let state = array<u32, 8>(
    prepared[0], prepared[1], prepared[2], prepared[3],
    prepared[4], prepared[5], prepared[6], prepared[7],
  );
  let block = array<u32, 16>(
    prepared[8], prepared[9], prepared[10], prepared[11],
    prepared[12], prepared[13], prepared[14], prepared[15],
    0u, 0u, 0u, 0u, 0u, 0u, nonce_high, nonce_low,
  );
  return compress(compress(state, block), PADDING_BLOCK);
}
