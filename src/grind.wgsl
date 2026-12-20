// The proof-of-work search on the GPU (see `gpu.rs`), appended to the WGSL implementation of the
// proof-of-work hash of a hash backend, which must define:
//
//   // Returns the values that are the same for all nonces.
//   fn prepare(dst: array<u32, 8>, seed: array<u32, 8>) -> array<u32, 16>
//
//   // Returns the proof-of-work hash of a nonce, given the values returned by `prepare`.
//   fn proof_of_work_hash(prepared: array<u32, 16>, nonce_high: u32, nonce_low: u32)
//       -> array<u32, 8>
//
// The proof-of-work hash of a nonce is the hash of the transcript `[seed, nonce]` with `dst` (see
// `Hasher::hash_transcript`), i.e. of `dst || 2 || seed || nonce`, where 2 is the length of the
// transcript and the nonce is a 64-bit integer, both encoded as 256-bit big-endian integers. `dst`,
// `seed` and the hash are given as eight big-endian 32-bit integers, and the nonce as its most and
// least significant 32 bits.
//
// The search runs in batches: `prepare_search` runs once per search, then `search` runs once per
// batch, with one invocation per nonce.

struct Params {
  // The domain separator tag of the proof-of-work hash.
  dst: array<vec4<u32>, 2>,
  // The seed of the proof-of-work hash.
  seed: array<vec4<u32>, 2>,
  // The least significant 32 bits of the first nonce of the batch.
  first_nonce_low: u32,
  // The most significant 32 bits of the first nonce of the batch.
  first_nonce_high: u32,
  // The number of nonces of the batch.
  batch_size: u32,
  // The minimum number of leading zero bits of a valid proof-of-work hash.
  grinding_bits: u32,
}

// The number of invocations of a workgroup of `search`. Must match `WORKGROUP_SIZE` in `gpu.rs`.
const WORKGROUP_SIZE: u32 = 64u;

@group(0) @binding(0) var<uniform> params: Params;

// The values returned by `prepare`, computed by `prepare_search`.
@group(0) @binding(1) var<storage, read_write> prepared: array<u32, 16>;

// The smallest offset of a valid nonce relative to the first nonce of the batch. The CPU sets it to
// 0xffffffff, which is never a valid offset, before every batch.
@group(0) @binding(2) var<storage, read_write> result: atomic<u32>;

fn unpack(values: array<vec4<u32>, 2>) -> array<u32, 8> {
  return array<u32, 8>(
    values[0].x, values[0].y, values[0].z, values[0].w,
    values[1].x, values[1].y, values[1].z, values[1].w,
  );
}

@compute @workgroup_size(1)
fn prepare_search() {
  prepared = prepare(unpack(params.dst), unpack(params.seed));
}

// Returns the number of leading zero bits of `hash`, read as a 256-bit big-endian integer.
fn count_leading_zeros(hash: array<u32, 8>) -> u32 {
  var count = 0u;
  for (var i = 0u; i < 8u; i++) {
    count += countLeadingZeros(hash[i]);
    if hash[i] != 0u {
      break;
    }
  }
  return count;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn search(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) local_index: u32,
) {
  let workgroup_index = workgroup_id.y * num_workgroups.x + workgroup_id.x;
  let offset = workgroup_index * WORKGROUP_SIZE + local_index;
  if offset >= params.batch_size {
    return;
  }
  let nonce_low = params.first_nonce_low + offset;
  let nonce_high = params.first_nonce_high + select(0u, 1u, nonce_low < offset);
  let hash = proof_of_work_hash(prepared, nonce_high, nonce_low);
  if count_leading_zeros(hash) >= params.grinding_bits {
    atomicMin(&result, offset);
  }
}
