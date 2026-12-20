// Keccak-256 (the original Keccak padding, as in Ethereum) and the proof-of-work hash of the
// Keccak-256 hash backend (see `grind.wgsl`).
//
// WGSL has no 64-bit integers, so every 64-bit lane of the Keccak state is a `vec2<u32>` with the
// least significant 32 bits in `x` and the most significant ones in `y`. The state is indexed by
// `x + 5 * y`.

// The round constants of Keccak-f[1600].
const ROUND_CONSTANTS = array<vec2<u32>, 24>(
  vec2<u32>(0x00000001u, 0x00000000u), vec2<u32>(0x00008082u, 0x00000000u),
  vec2<u32>(0x0000808au, 0x80000000u), vec2<u32>(0x80008000u, 0x80000000u),
  vec2<u32>(0x0000808bu, 0x00000000u), vec2<u32>(0x80000001u, 0x00000000u),
  vec2<u32>(0x80008081u, 0x80000000u), vec2<u32>(0x00008009u, 0x80000000u),
  vec2<u32>(0x0000008au, 0x00000000u), vec2<u32>(0x00000088u, 0x00000000u),
  vec2<u32>(0x80008009u, 0x00000000u), vec2<u32>(0x8000000au, 0x00000000u),
  vec2<u32>(0x8000808bu, 0x00000000u), vec2<u32>(0x0000008bu, 0x80000000u),
  vec2<u32>(0x00008089u, 0x80000000u), vec2<u32>(0x00008003u, 0x80000000u),
  vec2<u32>(0x00008002u, 0x80000000u), vec2<u32>(0x00000080u, 0x80000000u),
  vec2<u32>(0x0000800au, 0x00000000u), vec2<u32>(0x8000000au, 0x80000000u),
  vec2<u32>(0x80008081u, 0x80000000u), vec2<u32>(0x00008080u, 0x80000000u),
  vec2<u32>(0x80000001u, 0x00000000u), vec2<u32>(0x80008008u, 0x80000000u),
);

// The rotation offsets of the rho step, indexed by `x + 5 * y`.
const ROTATION_OFFSETS = array<u32, 25>(
  0u, 1u, 62u, 28u, 27u, 36u, 44u, 6u, 55u, 20u, 3u, 10u, 43u, 25u, 39u, 41u, 45u, 15u, 21u, 8u,
  18u, 2u, 61u, 56u, 14u,
);

// Rotates a 64-bit lane left by `n` bits, with `n < 64`.
fn rotate_left(lane: vec2<u32>, n: u32) -> vec2<u32> {
  let swapped = select(lane, lane.yx, n >= 32u);
  let shift = n % 32u;
  let rotated = vec2<u32>(
    (swapped.x << shift) | (swapped.y >> (32u - shift)),
    (swapped.y << shift) | (swapped.x >> (32u - shift)),
  );
  return select(rotated, swapped, shift == 0u);
}

// The Keccak-f[1600] permutation.
fn permute(state: array<vec2<u32>, 25>) -> array<vec2<u32>, 25> {
  var a = state;
  for (var round = 0u; round < 24u; round++) {
    // theta
    var c: array<vec2<u32>, 5>;
    for (var x = 0u; x < 5u; x++) {
      c[x] = a[x] ^ a[x + 5u] ^ a[x + 10u] ^ a[x + 15u] ^ a[x + 20u];
    }
    for (var x = 0u; x < 5u; x++) {
      let d = c[(x + 4u) % 5u] ^ rotate_left(c[(x + 1u) % 5u], 1u);
      for (var y = 0u; y < 5u; y++) {
        a[x + 5u * y] ^= d;
      }
    }
    // rho and pi
    var b: array<vec2<u32>, 25>;
    for (var x = 0u; x < 5u; x++) {
      for (var y = 0u; y < 5u; y++) {
        b[y + 5u * ((2u * x + 3u * y) % 5u)] =
            rotate_left(a[x + 5u * y], ROTATION_OFFSETS[x + 5u * y]);
      }
    }
    // chi
    for (var x = 0u; x < 5u; x++) {
      for (var y = 0u; y < 5u; y++) {
        a[x + 5u * y] = b[x + 5u * y] ^ (~b[(x + 1u) % 5u + 5u * y] & b[(x + 2u) % 5u + 5u * y]);
      }
    }
    // iota
    a[0] ^= ROUND_CONSTANTS[round];
  }
  return a;
}

// Reverses the order of the bytes of `x`, converting between big-endian and little-endian.
fn swap_bytes(x: u32) -> u32 {
  return (x << 24u) | ((x << 8u) & 0x00ff0000u) | ((x >> 8u) & 0x0000ff00u) | (x >> 24u);
}

// The proof-of-work message has 128 bytes, so Keccak-256 absorbs it in a single block of 136 bytes
// (17 lanes): lanes 0-3 hold `dst`, lanes 4-7 the length 2, lanes 8-11 the seed, lanes 12-15 the
// nonce, and lane 16 the padding. Lanes are little-endian, so `prepare` only converts `dst` and the
// seed to little-endian.

fn prepare(dst: array<u32, 8>, seed: array<u32, 8>) -> array<u32, 16> {
  var prepared: array<u32, 16>;
  for (var i = 0u; i < 8u; i++) {
    prepared[i] = swap_bytes(dst[i]);
    prepared[8u + i] = swap_bytes(seed[i]);
  }
  return prepared;
}

fn proof_of_work_hash(prepared: array<u32, 16>, nonce_high: u32, nonce_low: u32) -> array<u32, 8> {
  var values = prepared;
  var state: array<vec2<u32>, 25>;
  for (var i = 0u; i < 4u; i++) {
    state[i] = vec2<u32>(values[2u * i], values[2u * i + 1u]);
    state[8u + i] = vec2<u32>(values[8u + 2u * i], values[9u + 2u * i]);
  }
  // The length 2 is the last byte of lane 7.
  state[7] = vec2<u32>(0u, 0x02000000u);
  // The nonce is the last 8 bytes of lane 15.
  state[15] = vec2<u32>(swap_bytes(nonce_high), swap_bytes(nonce_low));
  // The padding: a 0x01 byte right after the message and a 0x80 byte at the end of the block.
  state[16] = vec2<u32>(0x00000001u, 0x80000000u);
  let output = permute(state);
  return array<u32, 8>(
    swap_bytes(output[0].x), swap_bytes(output[0].y), swap_bytes(output[1].x),
    swap_bytes(output[1].y), swap_bytes(output[2].x), swap_bytes(output[2].y),
    swap_bytes(output[3].x), swap_bytes(output[3].y),
  );
}
