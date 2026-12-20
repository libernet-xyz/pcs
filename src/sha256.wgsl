// SHA-256 (FIPS 180-4) and the proof-of-work hash of the SHA2 hash backend (see `grind.wgsl`).

// The SHA-256 initial state.
const INITIAL_STATE = array<u32, 8>(
  0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
);

// The SHA-256 round constants.
const K = array<u32, 64>(
  0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
  0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
  0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
  0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
  0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
  0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
  0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
  0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
  0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
  0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
  0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
  0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
  0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
  0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
  0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
  0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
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
fn compress(state: array<u32, 8>, block: array<u32, 16>) -> array<u32, 8> {
  var schedule: array<u32, 64>;
  for (var i = 0u; i < 16u; i++) {
    schedule[i] = block[i];
  }
  for (var i = 16u; i < 64u; i++) {
    schedule[i] = small_sigma1(schedule[i - 2u]) + schedule[i - 7u]
        + small_sigma0(schedule[i - 15u]) + schedule[i - 16u];
  }
  var a = state[0];
  var b = state[1];
  var c = state[2];
  var d = state[3];
  var e = state[4];
  var f = state[5];
  var g = state[6];
  var h = state[7];
  for (var i = 0u; i < 64u; i++) {
    let t1 = h + big_sigma1(e) + choose(e, f, g) + K[i] + schedule[i];
    let t2 = big_sigma0(a) + majority(a, b, c);
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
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
