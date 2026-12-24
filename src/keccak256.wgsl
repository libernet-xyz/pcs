// Keccak-256 (the original Keccak padding, as in Ethereum) and the proof-of-work hash of the
// Keccak-256 hash backend.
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

// The Keccak-f[1600] permutation.
//
// The body of the round is unrolled and keeps every lane in its own variable, because GPUs are slow
// at indexing local arrays with loop variables: `a7`, for example, is lane 7 of the state.
fn permute(state: array<vec2<u32>, 25>) -> array<vec2<u32>, 25> {
  var a0 = state[0];
  var a1 = state[1];
  var a2 = state[2];
  var a3 = state[3];
  var a4 = state[4];
  var a5 = state[5];
  var a6 = state[6];
  var a7 = state[7];
  var a8 = state[8];
  var a9 = state[9];
  var a10 = state[10];
  var a11 = state[11];
  var a12 = state[12];
  var a13 = state[13];
  var a14 = state[14];
  var a15 = state[15];
  var a16 = state[16];
  var a17 = state[17];
  var a18 = state[18];
  var a19 = state[19];
  var a20 = state[20];
  var a21 = state[21];
  var a22 = state[22];
  var a23 = state[23];
  var a24 = state[24];
  for (var round = 0u; round < 24u; round++) {
    // theta
    let c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
    let c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
    let c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
    let c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
    let c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;
    let d0 = c4 ^ vec2<u32>((c1.x << 1u) | (c1.y >> 31u), (c1.y << 1u) | (c1.x >> 31u));
    let d1 = c0 ^ vec2<u32>((c2.x << 1u) | (c2.y >> 31u), (c2.y << 1u) | (c2.x >> 31u));
    let d2 = c1 ^ vec2<u32>((c3.x << 1u) | (c3.y >> 31u), (c3.y << 1u) | (c3.x >> 31u));
    let d3 = c2 ^ vec2<u32>((c4.x << 1u) | (c4.y >> 31u), (c4.y << 1u) | (c4.x >> 31u));
    let d4 = c3 ^ vec2<u32>((c0.x << 1u) | (c0.y >> 31u), (c0.y << 1u) | (c0.x >> 31u));
    a0 ^= d0;
    a1 ^= d1;
    a2 ^= d2;
    a3 ^= d3;
    a4 ^= d4;
    a5 ^= d0;
    a6 ^= d1;
    a7 ^= d2;
    a8 ^= d3;
    a9 ^= d4;
    a10 ^= d0;
    a11 ^= d1;
    a12 ^= d2;
    a13 ^= d3;
    a14 ^= d4;
    a15 ^= d0;
    a16 ^= d1;
    a17 ^= d2;
    a18 ^= d3;
    a19 ^= d4;
    a20 ^= d0;
    a21 ^= d1;
    a22 ^= d2;
    a23 ^= d3;
    a24 ^= d4;
    // rho and pi
    let b0 = a0;
    let b1 = vec2<u32>((a6.y << 12u) | (a6.x >> 20u), (a6.x << 12u) | (a6.y >> 20u));
    let b2 = vec2<u32>((a12.y << 11u) | (a12.x >> 21u), (a12.x << 11u) | (a12.y >> 21u));
    let b3 = vec2<u32>((a18.x << 21u) | (a18.y >> 11u), (a18.y << 21u) | (a18.x >> 11u));
    let b4 = vec2<u32>((a24.x << 14u) | (a24.y >> 18u), (a24.y << 14u) | (a24.x >> 18u));
    let b5 = vec2<u32>((a3.x << 28u) | (a3.y >> 4u), (a3.y << 28u) | (a3.x >> 4u));
    let b6 = vec2<u32>((a9.x << 20u) | (a9.y >> 12u), (a9.y << 20u) | (a9.x >> 12u));
    let b7 = vec2<u32>((a10.x << 3u) | (a10.y >> 29u), (a10.y << 3u) | (a10.x >> 29u));
    let b8 = vec2<u32>((a16.y << 13u) | (a16.x >> 19u), (a16.x << 13u) | (a16.y >> 19u));
    let b9 = vec2<u32>((a22.y << 29u) | (a22.x >> 3u), (a22.x << 29u) | (a22.y >> 3u));
    let b10 = vec2<u32>((a1.x << 1u) | (a1.y >> 31u), (a1.y << 1u) | (a1.x >> 31u));
    let b11 = vec2<u32>((a7.x << 6u) | (a7.y >> 26u), (a7.y << 6u) | (a7.x >> 26u));
    let b12 = vec2<u32>((a13.x << 25u) | (a13.y >> 7u), (a13.y << 25u) | (a13.x >> 7u));
    let b13 = vec2<u32>((a19.x << 8u) | (a19.y >> 24u), (a19.y << 8u) | (a19.x >> 24u));
    let b14 = vec2<u32>((a20.x << 18u) | (a20.y >> 14u), (a20.y << 18u) | (a20.x >> 14u));
    let b15 = vec2<u32>((a4.x << 27u) | (a4.y >> 5u), (a4.y << 27u) | (a4.x >> 5u));
    let b16 = vec2<u32>((a5.y << 4u) | (a5.x >> 28u), (a5.x << 4u) | (a5.y >> 28u));
    let b17 = vec2<u32>((a11.x << 10u) | (a11.y >> 22u), (a11.y << 10u) | (a11.x >> 22u));
    let b18 = vec2<u32>((a17.x << 15u) | (a17.y >> 17u), (a17.y << 15u) | (a17.x >> 17u));
    let b19 = vec2<u32>((a23.y << 24u) | (a23.x >> 8u), (a23.x << 24u) | (a23.y >> 8u));
    let b20 = vec2<u32>((a2.y << 30u) | (a2.x >> 2u), (a2.x << 30u) | (a2.y >> 2u));
    let b21 = vec2<u32>((a8.y << 23u) | (a8.x >> 9u), (a8.x << 23u) | (a8.y >> 9u));
    let b22 = vec2<u32>((a14.y << 7u) | (a14.x >> 25u), (a14.x << 7u) | (a14.y >> 25u));
    let b23 = vec2<u32>((a15.y << 9u) | (a15.x >> 23u), (a15.x << 9u) | (a15.y >> 23u));
    let b24 = vec2<u32>((a21.x << 2u) | (a21.y >> 30u), (a21.y << 2u) | (a21.x >> 30u));
    // chi
    a0 = b0 ^ (~b1 & b2);
    a1 = b1 ^ (~b2 & b3);
    a2 = b2 ^ (~b3 & b4);
    a3 = b3 ^ (~b4 & b0);
    a4 = b4 ^ (~b0 & b1);
    a5 = b5 ^ (~b6 & b7);
    a6 = b6 ^ (~b7 & b8);
    a7 = b7 ^ (~b8 & b9);
    a8 = b8 ^ (~b9 & b5);
    a9 = b9 ^ (~b5 & b6);
    a10 = b10 ^ (~b11 & b12);
    a11 = b11 ^ (~b12 & b13);
    a12 = b12 ^ (~b13 & b14);
    a13 = b13 ^ (~b14 & b10);
    a14 = b14 ^ (~b10 & b11);
    a15 = b15 ^ (~b16 & b17);
    a16 = b16 ^ (~b17 & b18);
    a17 = b17 ^ (~b18 & b19);
    a18 = b18 ^ (~b19 & b15);
    a19 = b19 ^ (~b15 & b16);
    a20 = b20 ^ (~b21 & b22);
    a21 = b21 ^ (~b22 & b23);
    a22 = b22 ^ (~b23 & b24);
    a23 = b23 ^ (~b24 & b20);
    a24 = b24 ^ (~b20 & b21);
    // iota
    a0 ^= ROUND_CONSTANTS[round];
  }
  return array<vec2<u32>, 25>(
    a0, a1, a2, a3, a4,
    a5, a6, a7, a8, a9,
    a10, a11, a12, a13, a14,
    a15, a16, a17, a18, a19,
    a20, a21, a22, a23, a24,
  );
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
  var state: array<vec2<u32>, 25>;
  state[0] = vec2<u32>(prepared[0], prepared[1]);
  state[1] = vec2<u32>(prepared[2], prepared[3]);
  state[2] = vec2<u32>(prepared[4], prepared[5]);
  state[3] = vec2<u32>(prepared[6], prepared[7]);
  state[8] = vec2<u32>(prepared[8], prepared[9]);
  state[9] = vec2<u32>(prepared[10], prepared[11]);
  state[10] = vec2<u32>(prepared[12], prepared[13]);
  state[11] = vec2<u32>(prepared[14], prepared[15]);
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
