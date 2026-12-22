use anyhow::{Context, Result, anyhow};
use primitive_types::H256;
use starkom_ff::Field;
use std::fmt::Debug;
use std::pin::Pin;

/// The number of bits of a proof-of-work hash, which is also the most leading zero bits it can
/// have.
pub const PROOF_OF_WORK_BITS: usize = 256;

/// The largest valid value of [`Options::max_rounds`](`crate::deep::Options::max_rounds`), which is
/// also the value to use for no limit on the number of FRI rounds.
///
/// It's `2^32 - 1` on every platform, so that the same options are valid everywhere, e.g. on 64-bit
/// platforms and on `wasm32` alike, even though `usize` has different sizes.
pub const MAX_FRI_ROUNDS: usize = u32::MAX as usize;

/// `Send` and `Sync` on native platforms, no requirement on the web.
///
/// Some objects, such as GPU handles, can't be shared or sent across threads on the web.
#[cfg(not(target_family = "wasm"))]
pub trait WasmNotSendSync: Send + Sync {}

#[cfg(not(target_family = "wasm"))]
impl<T: Send + Sync> WasmNotSendSync for T {}

/// `Send` and `Sync` on native platforms, no requirement on the web.
///
/// Some objects, such as GPU handles, can't be shared or sent across threads on the web.
#[cfg(target_family = "wasm")]
pub trait WasmNotSendSync {}

#[cfg(target_family = "wasm")]
impl<T> WasmNotSendSync for T {}

/// The future returned by [`Grinder::grind_nonce`].
///
/// It's `Send` on native platforms, but not on the web, where some grinders aren't `Send`.
#[cfg(not(target_family = "wasm"))]
pub type GrindNonceFuture<'a> = Pin<Box<dyn Future<Output = Result<Option<u64>>> + Send + 'a>>;

/// The future returned by [`Grinder::grind_nonce`].
///
/// It's `Send` on native platforms, but not on the web, where some grinders aren't `Send`.
#[cfg(target_family = "wasm")]
pub type GrindNonceFuture<'a> = Pin<Box<dyn Future<Output = Result<Option<u64>>> + 'a>>;

/// Searches for proof-of-work nonces.
///
/// Provers grind with the grinder of their [`Options`](`crate::deep::Options::grinder`).
/// [`CpuGrinder`](`crate::CpuGrinder`) searches on a single CPU core, and with the `gpu` feature
/// the grinders of the `gpu` module search on the GPU.
///
/// Grinders are `Send` and `Sync` on native platforms, but not necessarily on the web (see
/// [`WasmNotSendSync`]).
pub trait Grinder: Debug + WasmNotSendSync {
    /// Carries out the search for a nonce that satisfies the requirement of `grinding_bits` leading
    /// zero bits. Returns `None` if none of the 2^64 nonces do.
    ///
    /// The proof-of-work hash of a nonce is
    /// [`hash_transcript(dst, &[seed, nonce])`](`crate::hash::Hasher::hash_transcript`), with the
    /// nonce encoded as a 256-bit big-endian integer and the hash read as a 256-bit big-endian
    /// integer. Grinders can search the nonces in any order, so different grinders can return
    /// different valid nonces.
    ///
    /// The result is a future because some grinders can only be awaited, e.g. GPU grinders in
    /// browsers; native callers can block on it with any executor.
    ///
    /// Returns an error if `grinding_bits` exceeds 256 or if the search fails.
    fn grind_nonce(&self, dst: H256, seed: H256, grinding_bits: usize) -> GrindNonceFuture<'_>;
}

/// The protocol parameters that a verifier requires from DEEP-FRI proofs (see
/// [`Proof::verify`](`crate::deep::Proof::verify`)).
///
/// They're the [`Options`](`crate::deep::Options`) without the FRI settings and the grinder, which
/// are up to the prover. A proof must have the same degree bound, security level and blowup factor,
/// and at least as many grinding bits (see
/// [`Options::satisfies`](`crate::deep::Options::satisfies`)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Requirements {
    /// The proven degree bound, which must be a power of 2.
    ///
    /// Honest provers commit polynomials of degree strictly less than this value, but a valid proof
    /// only guarantees a degree at most equal to it (see
    /// [`Proof::verify`](`crate::deep::Proof::verify`)).
    pub degree_bound: usize,

    /// The target security level in bits.
    ///
    /// Every FRI query provides a little less than half of [`blowup_log2`](`Self::blowup_log2`)
    /// bits of security and grinding provides [`grinding_bits`](`Self::grinding_bits`), so a proof
    /// has the smallest number of queries that reaches this many bits (see
    /// [`num_queries`](`crate::deep::num_queries`)). Any value is valid.
    pub security_bits: usize,

    /// The base-2 logarithm of the blowup factor, which must be greater than 0.
    ///
    /// The extended evaluation domain has `degree_bound * 2^blowup_log2` elements and its size must
    /// not exceed the 2-adicity of the base field.
    pub blowup_log2: usize,

    /// The number of grinding bits.
    ///
    /// The prover grinds a nonce whose proof-of-work hash has at least this many leading zero bits,
    /// which takes `2^grinding_bits` hash evaluations on average. Every `blowup_log2` bits of
    /// grinding save two FRI queries (see [`num_queries`](`crate::deep::num_queries`)). 0 disables
    /// grinding.
    ///
    /// Must be at most [`PROOF_OF_WORK_BITS`], the number of bits of the proof-of-work hash,
    /// because no hash can satisfy more. Values above [`security_bits`](`Self::security_bits`) are
    /// valid but save no further queries, because at least one query is always required.
    pub grinding_bits: usize,
}

impl Requirements {
    /// Returns the size of the extended evaluation domain, `degree_bound * 2^blowup_log2`.
    ///
    /// REQUIRES: the requirements must be [valid](`Self::validate`).
    pub fn extended_domain_size(&self) -> usize {
        self.degree_bound << self.blowup_log2
    }

    /// Checks that these requirements are valid for the field `F`, returning an error otherwise.
    pub fn validate<F: Field>(&self) -> Result<()> {
        if !self.degree_bound.is_power_of_two() {
            return Err(anyhow!(
                "invalid degree bound {} (not a power of two)",
                self.degree_bound
            ));
        }
        if self.blowup_log2 == 0 {
            return Err(anyhow!("invalid blowup factor 2^0"));
        }
        let degree_bound_log2 = self.degree_bound.trailing_zeros() as usize;
        let domain_size_log2 = degree_bound_log2
            .checked_add(self.blowup_log2)
            .context("invalid extended domain size (too large on this platform)")?;
        if domain_size_log2 > F::BaseField::S {
            return Err(anyhow!(
                "invalid extended domain size 2^{{{}+{}}} (exceeds the 2-adicity of the field, {})",
                degree_bound_log2,
                self.blowup_log2,
                F::BaseField::S
            ));
        }
        if self.grinding_bits > PROOF_OF_WORK_BITS {
            return Err(anyhow!(
                "invalid number of grinding bits {} (exceeds {PROOF_OF_WORK_BITS})",
                self.grinding_bits
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use starkom_bluesky::Scalar as BS;
    use starkom_goldilocks::GL4;

    fn make_requirements(
        degree_bound: usize,
        blowup_log2: usize,
        grinding_bits: usize,
    ) -> Requirements {
        Requirements {
            degree_bound,
            security_bits: 128,
            blowup_log2,
            grinding_bits,
        }
    }

    #[test]
    fn test_valid_requirements() {
        assert!(make_requirements(4, 2, 8).validate::<BS>().is_ok());
        assert!(make_requirements(4, 2, 8).validate::<GL4>().is_ok());
        assert!(make_requirements(1 << 59, 3, 0).validate::<BS>().is_ok());
        assert!(make_requirements(1 << 29, 3, 0).validate::<GL4>().is_ok());
        assert!(make_requirements(4, 2, 256).validate::<BS>().is_ok());
        assert!(make_requirements(4, 2, 256).validate::<GL4>().is_ok());
    }

    #[test]
    fn test_invalid_requirements() {
        assert!(make_requirements(0, 2, 0).validate::<BS>().is_err());
        assert!(make_requirements(6, 2, 0).validate::<BS>().is_err());
        assert!(make_requirements(4, 0, 0).validate::<BS>().is_err());
        assert!(make_requirements(1 << 60, 3, 0).validate::<BS>().is_err());
        assert!(make_requirements(1 << 30, 3, 0).validate::<GL4>().is_err());
        assert!(
            make_requirements(4, usize::MAX, 0)
                .validate::<BS>()
                .is_err()
        );
        assert!(make_requirements(4, 2, 257).validate::<BS>().is_err());
    }
}
