use crate::utils;
use anyhow::{Context, Result, anyhow};
use primitive_types::{H256, U256};
use std::fmt::Debug;
use std::marker::PhantomData;
use std::ops::RangeInclusive;
use std::pin::Pin;
use std::sync::Mutex;
use std::time::Duration;
use web_time::Instant;

/// Largest allowed value of [`Options::max_batch_size`].
pub const MAX_BATCH_SIZE: usize = 1 << 31;

/// The number of invocations of a workgroup of the search. Must match `WORKGROUP_SIZE` in
/// `grind.wgsl`.
const WORKGROUP_SIZE: usize = 64;

/// The value of the result buffer of the search when no nonce of a batch is valid.
const NOT_FOUND: u32 = u32::MAX;

/// The hash-agnostic part of the search shader, appended to the WGSL implementation of a
/// proof-of-work hash.
const GRIND_SHADER: &str = include_str!("grind.wgsl");

/// The size of the `Params` of the search shader, in bytes: the domain separator tag and the seed,
/// eight 32-bit integers each, followed by the first nonce of the batch (least significant half
/// first), the batch size, and the number of grinding bits, all as 32-bit integers.
const PARAMS_SIZE: usize = 80;

/// The future returned by [`GpuGrinder::grind_nonce`].
///
/// It's `Send` on native platforms, but not on the web, where the GPU objects aren't `Send`.
#[cfg(not(target_family = "wasm"))]
pub type GrindNonceFuture<'a> = Pin<Box<dyn Future<Output = Result<Option<u64>>> + Send + 'a>>;

/// The future returned by [`GpuGrinder::grind_nonce`].
///
/// It's `Send` on native platforms, but not on the web, where the GPU objects aren't `Send`.
#[cfg(target_family = "wasm")]
pub type GrindNonceFuture<'a> = Pin<Box<dyn Future<Output = Result<Option<u64>>> + 'a>>;

/// [`GpuGrinder`] settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The longest time, in milliseconds, that a batch should keep the GPU busy.
    ///
    /// The grinder adapts the size of its batches so that each one takes about this long at most.
    /// Must be at least 1. The default is 16.
    pub max_gpu_stall_millis: usize,

    /// The number of nonces of the first batch of a grinder.
    ///
    /// Must be at least 1 and at most [`Self::max_batch_size`]. The default is 256.
    pub initial_batch_size: usize,

    /// The largest number of nonces of a batch.
    ///
    /// Must be at least [`Self::initial_batch_size`] and at most [`MAX_BATCH_SIZE`] (the latter is
    /// the default).
    pub max_batch_size: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_gpu_stall_millis: 16,
            initial_batch_size: 256,
            max_batch_size: MAX_BATCH_SIZE,
        }
    }
}

impl Options {
    /// Checks that these options are valid (see the requirements of every field), returning an
    /// error otherwise.
    pub fn validate(&self) -> Result<()> {
        if self.max_gpu_stall_millis == 0 {
            return Err(anyhow!("invalid maximum GPU stall of 0 ms"));
        }
        if self.initial_batch_size == 0 {
            return Err(anyhow!("invalid initial batch size 0"));
        }
        if self.max_batch_size < self.initial_batch_size {
            return Err(anyhow!(
                "invalid maximum batch size {} (less than the initial batch size {})",
                self.max_batch_size,
                self.initial_batch_size
            ));
        }
        if self.max_batch_size > MAX_BATCH_SIZE {
            return Err(anyhow!(
                "invalid maximum batch size {} (exceeds {MAX_BATCH_SIZE})",
                self.max_batch_size
            ));
        }
        Ok(())
    }

    /// Returns [`Self::max_gpu_stall_millis`] as a [`Duration`].
    fn max_gpu_stall(&self) -> Duration {
        Duration::from_millis(self.max_gpu_stall_millis as u64)
    }
}

/// Searches for proof-of-work nonces on the GPU.
///
/// Every hash backend has its own grinder, e.g. [`Sha2GpuGrinder`] and [`Keccak256GpuGrinder`].
///
/// Opening the GPU and compiling the search shader takes a while, so a grinder is meant to be
/// created once and kept for all the proofs to make. Every search has its own buffers, so several
/// searches can also run on the same grinder at the same time, sharing the GPU. Grinders are `Send`
/// and `Sync` on native platforms, but not on the web, where the GPU objects aren't.
///
/// The search runs in batches so that it doesn't keep the GPU busy for more than a few milliseconds
/// at a time, starting with a small batch and adapting its size to the speed of the GPU. A grinder
/// remembers the size it adapted to, so that only its first search starts small.
///
/// Only available with the `gpu` feature.
pub trait GpuGrinder: Debug + wgpu::WasmNotSendSync {
    /// Carries out the search for a nonce that satisfies the requirement of `grinding_bits` leading
    /// zero bits. Returns `None` if none of the 2^64 nonces do.
    ///
    /// The proof-of-work hash of a nonce is
    /// [`hash_transcript(dst, &[seed, nonce])`](`crate::hash::Hasher::hash_transcript`), with the
    /// nonce encoded as a 256-bit big-endian integer and the hash read as a 256-bit big-endian
    /// integer, so the result is the same as that of a sequential search on the CPU. The grinders
    /// of this crate also check the result on the CPU before returning it.
    ///
    /// The result is a future because in browsers the GPU can only be awaited; native callers can
    /// block on it with any executor, e.g. `pollster::block_on`.
    ///
    /// Returns an error if `grinding_bits` exceeds 256 or if the GPU fails.
    fn grind_nonce(&self, dst: H256, seed: H256, grinding_bits: usize) -> GrindNonceFuture<'_>;
}

/// The [`GpuGrinder`] of the [SHA2 hash backend](`crate::hash::Sha2Hash`).
///
/// Create it with `Sha2GpuGrinder::new(options)`, or with
/// [`Hasher::gpu_grinder`](`crate::hash::Hasher::gpu_grinder`) without naming it.
pub type Sha2GpuGrinder = internal::GpuGrinderImpl<sha2::Sha256>;

/// The [`GpuGrinder`] of the [Keccak-256 hash backend](`crate::hash::Keccak256Hash`).
///
/// Create it with `Keccak256GpuGrinder::new(options)`, or with
/// [`Hasher::gpu_grinder`](`crate::hash::Hasher::gpu_grinder`) without naming it.
pub type Keccak256GpuGrinder = internal::GpuGrinderImpl<sha3::Keccak256>;

/// Chooses the number of nonces of every batch of the proof-of-work search, adapting it to the
/// speed of the GPU so that a batch takes about [`Options::max_gpu_stall_millis`] at most.
///
/// The adaptive sizer starts with a search phase beginning with a batch of
/// [`Options::initial_batch_size`] nonces; when the processing time exceeds
/// [`Options::max_gpu_stall_millis`] it switches to the adaptive phase that resizes the batch
/// proportionally so that the estimated processing time fits within
/// [`Options::max_gpu_stall_millis`] again. The batch size never exceeds
/// [`Options::max_batch_size`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchSizer {
    /// The search phase, with the current batch size.
    Search(usize),
    /// The adapt phase, with the current batch size.
    Adapt(usize),
}

impl BatchSizer {
    fn new(options: &Options) -> Self {
        Self::Search(options.initial_batch_size)
    }

    fn batch_size(self) -> usize {
        match self {
            Self::Search(batch_size) | Self::Adapt(batch_size) => batch_size,
        }
    }

    /// Returns the batch sizer to use after a batch of the current size took `elapsed`.
    fn update(self, elapsed: Duration, options: &Options) -> Self {
        match self {
            Self::Search(batch_size) if elapsed > options.max_gpu_stall() => {
                Self::Adapt((batch_size / 2).max(options.initial_batch_size))
            }
            Self::Search(batch_size) if batch_size < options.max_batch_size => {
                Self::Search((batch_size * 2).min(options.max_batch_size))
            }
            Self::Search(batch_size) => Self::Adapt(batch_size),
            Self::Adapt(batch_size) => {
                let batch_size = batch_size as u128;
                let elapsed = elapsed.as_nanos();
                let limit = options.max_gpu_stall().as_nanos();
                let batch_size = if elapsed <= limit {
                    batch_size * (2 * limit - elapsed) / limit
                } else {
                    batch_size * limit / elapsed
                };
                Self::Adapt(batch_size.clamp(
                    options.initial_batch_size as u128,
                    options.max_batch_size as u128,
                ) as usize)
            }
        }
    }
}

/// A GPU device and its queue.
#[derive(Debug)]
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    async fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .context("no GPU available")?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("starkom-pcs"),
                required_limits: wgpu::Limits::downlevel_defaults(),
                ..Default::default()
            })
            .await
            .context("cannot open the GPU")?;
        Ok(Self { device, queue })
    }

    /// Compiles a WGSL shader and returns the compute pipeline of its `entry_point`.
    fn create_pipeline(&self, shader: &str, entry_point: &str) -> wgpu::ComputePipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
    }

    fn create_buffer(&self, size: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size as u64,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Creates a bind group for group 0 of `pipeline`, binding the i-th buffer to binding i.
    fn create_bind_group(
        &self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Submits a dispatch of `pipeline` with `bind_group` and the given number of workgroups along
    /// the X and Y axes, followed by a copy of `source` into `destination` if they're provided.
    fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        num_workgroups: (u32, u32),
        copy: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(num_workgroups.0, num_workgroups.1, 1);
        }
        if let Some((source, destination)) = copy {
            encoder.copy_buffer_to_buffer(source, 0, destination, 0, source.size());
        }
        self.queue.submit([encoder.finish()]);
    }

    /// Writes 32-bit integers into a buffer, which must have been created with
    /// [`wgpu::BufferUsages::COPY_DST`].
    fn write_buffer(&self, buffer: &wgpu::Buffer, u32s: &[u32]) {
        let bytes: Vec<u8> = u32s.iter().copied().flat_map(u32::to_le_bytes).collect();
        self.queue.write_buffer(buffer, 0, &bytes);
    }

    /// Reads the 32-bit integers of `buffer`, which must have been created with
    /// [`wgpu::BufferUsages::MAP_READ`], after all submitted commands have completed.
    ///
    /// On the web the GPU can only be awaited, so the result is a future even on native platforms,
    /// where it's always ready.
    async fn read_buffer(&self, buffer: &wgpu::Buffer) -> Result<Vec<u32>> {
        let (sender, receiver) = futures_channel::oneshot::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            // The receiver is only dropped if this function is cancelled, which makes the result
            // irrelevant.
            let _ = sender.send(result);
        });
        #[cfg(not(target_family = "wasm"))]
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver
            .await?
            .context("cannot read the results from the GPU")?;
        let view = buffer.get_mapped_range(..)?;
        let (chunks, _) = view.as_chunks::<4>();
        let u32s = chunks.iter().copied().map(u32::from_le_bytes).collect();
        drop(view);
        buffer.unmap();
        Ok(u32s)
    }
}

/// Returns the dispatch size, in workgroups along the X and Y axes, that covers `num_invocations`
/// invocations within the limits of the device.
fn dispatch_size(num_invocations: usize, max_workgroups_per_dimension: u32) -> (u32, u32) {
    let num_workgroups = num_invocations.div_ceil(WORKGROUP_SIZE);
    let width = num_workgroups.min(max_workgroups_per_dimension as usize);
    (width as u32, num_workgroups.div_ceil(width) as u32)
}

/// Converts a hash into eight big-endian 32-bit integers.
fn hash_to_u32s(hash: H256) -> [u32; 8] {
    let (chunks, _) = hash.as_bytes().as_chunks::<4>();
    std::array::from_fn(|i| u32::from_be_bytes(chunks[i]))
}

/// The buffers of a single search, so that several searches can run on the same grinder at the
/// same time.
struct SearchBuffers {
    params: wgpu::Buffer,
    result: wgpu::Buffer,
    readback: wgpu::Buffer,
    prepare_bind_group: wgpu::BindGroup,
    search_bind_group: wgpu::BindGroup,
}

mod internal {
    use super::*;
    use sha2::Digest;

    /// A hash function with a WGSL implementation of its proof-of-work hash (see `grind.wgsl`).
    ///
    /// The hash function itself computes the proof-of-work hash on the CPU, to check the results of
    /// the GPU.
    pub trait GpuHash: Digest + Debug + 'static {
        /// The WGSL implementation of the proof-of-work hash.
        const SHADER: &'static str;
    }

    impl GpuHash for sha2::Sha256 {
        const SHADER: &'static str = include_str!("sha256.wgsl");
    }

    impl GpuHash for sha3::Keccak256 {
        const SHADER: &'static str = include_str!("keccak256.wgsl");
    }

    /// The [`GpuGrinder`] of the proof-of-work hash computed with `H`.
    #[derive(Debug)]
    pub struct GpuGrinderImpl<H: GpuHash> {
        gpu: Gpu,
        prepare_pipeline: wgpu::ComputePipeline,
        search_pipeline: wgpu::ComputePipeline,
        options: Options,
        /// The batch sizer after the latest batch, so that every search resumes the adaptation of
        /// the previous ones rather than starting from [`Options::initial_batch_size`] again.
        batch_sizer: Mutex<BatchSizer>,
        _hash: PhantomData<fn() -> H>,
    }

    impl<H: GpuHash> GpuGrinderImpl<H> {
        /// Opens the GPU and compiles the search shader, which takes a while: keep the grinder for
        /// all the proofs to make.
        ///
        /// The result is a future because in browsers the GPU can only be awaited; native callers
        /// can block on it with any executor, e.g. `pollster::block_on`.
        ///
        /// Returns an error if `options` are invalid (see [`Options::validate`]) or if no GPU is
        /// available.
        pub async fn new(options: Options) -> Result<Self> {
            options.validate()?;
            let gpu = Gpu::new().await?;
            let shader = format!("{}{GRIND_SHADER}", H::SHADER);
            let prepare_pipeline = gpu.create_pipeline(&shader, "prepare_search");
            let search_pipeline = gpu.create_pipeline(&shader, "search");
            Ok(Self {
                gpu,
                prepare_pipeline,
                search_pipeline,
                options,
                batch_sizer: Mutex::new(BatchSizer::new(&options)),
                _hash: PhantomData,
            })
        }

        /// Returns the batch sizer that the next search starts with.
        #[cfg(test)]
        pub(super) fn batch_sizer(&self) -> BatchSizer {
            *self.batch_sizer.lock().unwrap()
        }

        /// Computes the proof-of-work hash of a nonce on the CPU, i.e. the hash of the transcript
        /// `[seed, nonce]` with `dst` (see
        /// [`Hasher::hash_transcript`](`crate::hash::Hasher::hash_transcript`)).
        fn proof_of_work_hash(dst: H256, seed: H256, nonce: u64) -> H256 {
            let mut hasher = H::new();
            hasher.update(dst.as_bytes());
            hasher.update(U256::from(2).to_big_endian());
            hasher.update(seed.as_bytes());
            hasher.update(utils::encode_u64(nonce).as_bytes());
            H256::from_slice(hasher.finalize().as_slice())
        }

        fn create_search_buffers(&self) -> SearchBuffers {
            let params = self.gpu.create_buffer(
                PARAMS_SIZE,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let prepared = self.gpu.create_buffer(64, wgpu::BufferUsages::STORAGE);
            let result = self.gpu.create_buffer(
                4,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
            let readback = self.gpu.create_buffer(
                4,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
            let prepare_bind_group = self
                .gpu
                .create_bind_group(&self.prepare_pipeline, &[&params, &prepared]);
            let search_bind_group = self
                .gpu
                .create_bind_group(&self.search_pipeline, &[&params, &prepared, &result]);
            SearchBuffers {
                params,
                result,
                readback,
                prepare_bind_group,
                search_bind_group,
            }
        }

        /// Runs a batch of `batch_size` nonces with the given `Params` of the search shader,
        /// returning the offset of the first valid nonce relative to the first nonce of the batch,
        /// if any.
        async fn run_batch(
            &self,
            buffers: &SearchBuffers,
            params: &[u32; PARAMS_SIZE / 4],
            batch_size: usize,
        ) -> Result<Option<usize>> {
            self.gpu.write_buffer(&buffers.params, params);
            self.gpu.write_buffer(&buffers.result, &[NOT_FOUND]);
            self.gpu.dispatch(
                &self.search_pipeline,
                &buffers.search_bind_group,
                dispatch_size(
                    batch_size,
                    self.gpu
                        .device
                        .limits()
                        .max_compute_workgroups_per_dimension,
                ),
                Some((&buffers.result, &buffers.readback)),
            );
            let offset = self.gpu.read_buffer(&buffers.readback).await?[0];
            Ok((offset != NOT_FOUND).then_some(offset as usize))
        }

        /// Like [`GpuGrinder::grind_nonce`], but only searches `nonces`, in order, in batches sized
        /// by a [`BatchSizer`].
        pub(super) async fn grind_nonce_in_range(
            &self,
            dst: H256,
            seed: H256,
            grinding_bits: usize,
            nonces: RangeInclusive<u64>,
        ) -> Result<Option<u64>> {
            if grinding_bits > 8 * H256::len_bytes() {
                return Err(anyhow!(
                    "invalid number of grinding bits {grinding_bits} (exceeds 256)"
                ));
            }
            let buffers = self.create_search_buffers();
            let mut params = [0u32; PARAMS_SIZE / 4];
            params[0..8].copy_from_slice(&hash_to_u32s(dst));
            params[8..16].copy_from_slice(&hash_to_u32s(seed));
            params[19] = grinding_bits as u32;
            self.gpu.write_buffer(&buffers.params, &params);
            self.gpu.dispatch(
                &self.prepare_pipeline,
                &buffers.prepare_bind_group,
                (1, 1),
                None,
            );
            let mut next = *nonces.start() as u128;
            let end = *nonces.end() as u128 + 1;
            let mut sizer = *self.batch_sizer.lock().unwrap();
            while next < end {
                let batch_size = (end - next).min(sizer.batch_size() as u128) as usize;
                params[16] = next as u32;
                params[17] = (next >> 32) as u32;
                params[18] = batch_size as u32;
                let start = Instant::now();
                let offset = self.run_batch(&buffers, &params, batch_size).await?;
                // A batch cut short by the end of `nonces` doesn't tell how long a full one takes.
                if batch_size == sizer.batch_size() {
                    sizer = sizer.update(start.elapsed(), &self.options);
                    *self.batch_sizer.lock().unwrap() = sizer;
                }
                if let Some(offset) = offset {
                    let nonce = next as u64 + offset as u64;
                    let hash = Self::proof_of_work_hash(dst, seed, nonce);
                    if (U256::from_big_endian(hash.as_bytes()).leading_zeros() as usize)
                        < grinding_bits
                    {
                        return Err(anyhow!("the GPU found an invalid nonce {nonce}"));
                    }
                    return Ok(Some(nonce));
                }
                next += batch_size as u128;
            }
            Ok(None)
        }
    }

    impl<H: GpuHash> GpuGrinder for GpuGrinderImpl<H> {
        fn grind_nonce(&self, dst: H256, seed: H256, grinding_bits: usize) -> GrindNonceFuture<'_> {
            Box::pin(self.grind_nonce_in_range(dst, seed, grinding_bits, 0..=u64::MAX))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::{Hasher, Keccak256Hash, Sha2Hash};
    use internal::{GpuGrinderImpl, GpuHash};
    use pollster::block_on;
    use sha2::Digest;
    use starkom_bluesky::Scalar as BS;
    use std::str::FromStr;

    fn parse<V: FromStr<Err: std::fmt::Debug>>(s: &'static str) -> V {
        s.parse().unwrap()
    }

    #[test]
    fn test_default_options() {
        let options = Options::default();
        assert_eq!(options.max_gpu_stall_millis, 16);
        assert_eq!(options.initial_batch_size, 256);
        assert_eq!(options.max_batch_size, 1 << 31);
    }

    fn test_valid_options_impl(
        max_gpu_stall_millis: usize,
        initial_batch_size: usize,
        max_batch_size: usize,
    ) {
        let options = Options {
            max_gpu_stall_millis,
            initial_batch_size,
            max_batch_size,
        };
        assert!(options.validate().is_ok());
    }

    #[test]
    fn test_valid_options() {
        test_valid_options_impl(16, 256, 1 << 31);
        test_valid_options_impl(1, 1, 1);
        test_valid_options_impl(10, 300, 1000);
        test_valid_options_impl(100, 1 << 31, 1 << 31);
    }

    fn test_invalid_options_impl(
        max_gpu_stall_millis: usize,
        initial_batch_size: usize,
        max_batch_size: usize,
    ) {
        let options = Options {
            max_gpu_stall_millis,
            initial_batch_size,
            max_batch_size,
        };
        assert!(options.validate().is_err());
    }

    #[test]
    fn test_invalid_options() {
        test_invalid_options_impl(0, 256, 1 << 31);
        test_invalid_options_impl(16, 0, 1 << 31);
        test_invalid_options_impl(16, 256, 255);
        test_invalid_options_impl(16, 256, (1 << 31) + 1);
    }

    fn test_batch_sizer_update_with_options_impl(
        options: &Options,
        sizer: BatchSizer,
        elapsed_millis: usize,
        expected: BatchSizer,
    ) {
        assert_eq!(
            sizer.update(Duration::from_millis(elapsed_millis as u64), options),
            expected
        );
    }

    fn test_batch_sizer_update_impl(
        sizer: BatchSizer,
        elapsed_millis: usize,
        expected: BatchSizer,
    ) {
        test_batch_sizer_update_with_options_impl(
            &Options::default(),
            sizer,
            elapsed_millis,
            expected,
        );
    }

    #[test]
    fn test_initial_batch_size() {
        let options = Options {
            initial_batch_size: 1000,
            ..Default::default()
        };
        assert_eq!(
            BatchSizer::new(&Options::default()),
            BatchSizer::Search(256)
        );
        assert_eq!(BatchSizer::new(&options), BatchSizer::Search(1000));
        assert_eq!(BatchSizer::new(&options).batch_size(), 1000);
    }

    #[test]
    fn test_batch_sizer_search_phase() {
        test_batch_sizer_update_impl(BatchSizer::Search(256), 0, BatchSizer::Search(512));
        test_batch_sizer_update_impl(BatchSizer::Search(256), 16, BatchSizer::Search(512));
        test_batch_sizer_update_impl(BatchSizer::Search(1024), 1, BatchSizer::Search(2048));
        test_batch_sizer_update_impl(BatchSizer::Search(1024), 16, BatchSizer::Search(2048));
    }

    #[test]
    fn test_batch_sizer_end_of_search_phase() {
        test_batch_sizer_update_impl(BatchSizer::Search(1024), 17, BatchSizer::Adapt(512));
        test_batch_sizer_update_impl(BatchSizer::Search(1024), 1000, BatchSizer::Adapt(512));
        test_batch_sizer_update_impl(BatchSizer::Search(256), 17, BatchSizer::Adapt(256));
        test_batch_sizer_update_impl(BatchSizer::Search(1 << 31), 1, BatchSizer::Adapt(1 << 31));
        test_batch_sizer_update_impl(BatchSizer::Search(1 << 31), 17, BatchSizer::Adapt(1 << 30));
    }

    #[test]
    fn test_batch_sizer_adapt_phase() {
        test_batch_sizer_update_impl(BatchSizer::Adapt(1024), 0, BatchSizer::Adapt(2048));
        test_batch_sizer_update_impl(BatchSizer::Adapt(1024), 4, BatchSizer::Adapt(1792));
        test_batch_sizer_update_impl(BatchSizer::Adapt(1000), 8, BatchSizer::Adapt(1500));
        test_batch_sizer_update_impl(BatchSizer::Adapt(1000), 12, BatchSizer::Adapt(1250));
        test_batch_sizer_update_impl(BatchSizer::Adapt(1000), 16, BatchSizer::Adapt(1000));
        test_batch_sizer_update_impl(BatchSizer::Adapt(1000), 20, BatchSizer::Adapt(800));
        test_batch_sizer_update_impl(BatchSizer::Adapt(1000), 32, BatchSizer::Adapt(500));
        test_batch_sizer_update_impl(BatchSizer::Adapt(10000), 160, BatchSizer::Adapt(1000));
    }

    #[test]
    fn test_batch_sizer_adapt_phase_limits() {
        test_batch_sizer_update_impl(BatchSizer::Adapt(1000), 160, BatchSizer::Adapt(256));
        test_batch_sizer_update_impl(BatchSizer::Adapt(256), 1000, BatchSizer::Adapt(256));
        test_batch_sizer_update_impl(BatchSizer::Adapt(1 << 30), 0, BatchSizer::Adapt(1 << 31));
        test_batch_sizer_update_impl(BatchSizer::Adapt(1 << 31), 0, BatchSizer::Adapt(1 << 31));
    }

    #[test]
    fn test_batch_sizer_with_options() {
        let options = Options {
            max_gpu_stall_millis: 10,
            initial_batch_size: 300,
            max_batch_size: 1000,
        };
        let sizer = BatchSizer::Search(300);
        test_batch_sizer_update_with_options_impl(&options, sizer, 10, BatchSizer::Search(600));
        let sizer = BatchSizer::Search(600);
        test_batch_sizer_update_with_options_impl(&options, sizer, 10, BatchSizer::Search(1000));
        test_batch_sizer_update_with_options_impl(&options, sizer, 11, BatchSizer::Adapt(300));
        let sizer = BatchSizer::Search(1000);
        test_batch_sizer_update_with_options_impl(&options, sizer, 10, BatchSizer::Adapt(1000));
        let sizer = BatchSizer::Adapt(600);
        test_batch_sizer_update_with_options_impl(&options, sizer, 5, BatchSizer::Adapt(900));
        let sizer = BatchSizer::Adapt(800);
        test_batch_sizer_update_with_options_impl(&options, sizer, 5, BatchSizer::Adapt(1000));
        let sizer = BatchSizer::Adapt(400);
        test_batch_sizer_update_with_options_impl(&options, sizer, 20, BatchSizer::Adapt(300));
    }

    #[test]
    fn test_dispatch_size() {
        assert_eq!(dispatch_size(1, 65535), (1, 1));
        assert_eq!(dispatch_size(64, 65535), (1, 1));
        assert_eq!(dispatch_size(65, 65535), (2, 1));
        assert_eq!(dispatch_size(64 * 65535, 65535), (65535, 1));
        assert_eq!(dispatch_size(64 * 65535 + 1, 65535), (65535, 2));
        assert_eq!(dispatch_size(1 << 31, 65535), (65535, 513));
    }

    #[test]
    fn test_hash_to_u32s() {
        assert_eq!(
            hash_to_u32s(parse(
                "0x0123456789abcdef00112233445566778899aabbccddeeff0f1e2d3c4b5a6978"
            )),
            [
                0x01234567, 0x89abcdef, 0x00112233, 0x44556677, 0x8899aabb, 0xccddeeff, 0x0f1e2d3c,
                0x4b5a6978,
            ]
        );
    }

    /// Runs a single invocation of the `main` entry point of a WGSL shader that reads 32-bit
    /// integers from `inputs` and writes eight 32-bit integers to `outputs`.
    struct ShaderHarness {
        gpu: Gpu,
        pipeline: wgpu::ComputePipeline,
    }

    impl ShaderHarness {
        /// The bindings of the harness, prepended to `main`.
        const BINDINGS: &str = "
@group(0) @binding(0) var<storage, read> inputs: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputs: array<u32, 8>;
";

        fn new(hash_shader: &str, main: &str) -> Self {
            let gpu = block_on(Gpu::new()).unwrap();
            let shader = format!("{hash_shader}{}{main}", Self::BINDINGS);
            let pipeline = gpu.create_pipeline(&shader, "main");
            Self { gpu, pipeline }
        }

        fn run(&self, inputs: &[u32]) -> Vec<u32> {
            let input_buffer = self.gpu.create_buffer(
                4 * inputs.len(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            self.gpu.write_buffer(&input_buffer, inputs);
            let output_buffer = self.gpu.create_buffer(
                32,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let readback = self.gpu.create_buffer(
                32,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
            let bind_group = self
                .gpu
                .create_bind_group(&self.pipeline, &[&input_buffer, &output_buffer]);
            self.gpu.dispatch(
                &self.pipeline,
                &bind_group,
                (1, 1),
                Some((&output_buffer, &readback)),
            );
            block_on(self.gpu.read_buffer(&readback)).unwrap()
        }
    }

    /// Hashes a padded message, given as big-endian 32-bit integers, with SHA-256.
    const SHA256_MAIN: &str = "
@compute @workgroup_size(1)
fn main() {
  var state = INITIAL_STATE;
  for (var i = 0u; i < arrayLength(&inputs) / 16u; i++) {
var block: array<u32, 16>;
for (var j = 0u; j < 16u; j++) {
  block[j] = inputs[16u * i + j];
}
state = compress(state, block);
  }
  outputs = state;
}
";

    /// Hashes a padded message, given as little-endian 32-bit integers, with Keccak-256,
    /// writing the first four lanes of the output.
    const KECCAK256_MAIN: &str = "
@compute @workgroup_size(1)
fn main() {
  var state: array<vec2<u32>, 25>;
  for (var i = 0u; i < arrayLength(&inputs) / 34u; i++) {
for (var j = 0u; j < 17u; j++) {
  state[j] ^= vec2<u32>(inputs[34u * i + 2u * j], inputs[34u * i + 2u * j + 1u]);
}
state = permute(state);
  }
  for (var j = 0u; j < 4u; j++) {
outputs[2u * j] = state[j].x;
outputs[2u * j + 1u] = state[j].y;
  }
}
";

    /// Computes the proof-of-work hash of the nonce in `inputs[16..18]` (most significant half
    /// first), with the domain separator tag in `inputs[0..8]` and the seed in `inputs[8..16]`.
    const PROOF_OF_WORK_MAIN: &str = "
@compute @workgroup_size(1)
fn main() {
  var dst: array<u32, 8>;
  var seed: array<u32, 8>;
  for (var i = 0u; i < 8u; i++) {
dst[i] = inputs[i];
seed[i] = inputs[8u + i];
  }
  outputs = proof_of_work_hash(prepare(dst, seed), inputs[16], inputs[17]);
}
";

    /// Returns a message of `length` bytes with arbitrary content.
    fn make_message(length: usize) -> Vec<u8> {
        (0..length).map(|i| (i * 37 + 11) as u8).collect()
    }

    /// Pads a message for SHA-256 and converts it into big-endian 32-bit integers.
    fn pad_sha256(message: &[u8]) -> Vec<u32> {
        let mut padded = message.to_vec();
        padded.push(0x80);
        padded.resize((padded.len() + 8).next_multiple_of(64) - 8, 0);
        padded.extend_from_slice(&((8 * message.len()) as u64).to_be_bytes());
        let (chunks, _) = padded.as_chunks::<4>();
        chunks.iter().copied().map(u32::from_be_bytes).collect()
    }

    /// Pads a message for Keccak-256 and converts it into little-endian 32-bit integers.
    fn pad_keccak256(message: &[u8]) -> Vec<u32> {
        let mut padded = message.to_vec();
        padded.push(0x01);
        padded.resize(padded.len().next_multiple_of(136), 0);
        *padded.last_mut().unwrap() |= 0x80;
        let (chunks, _) = padded.as_chunks::<4>();
        chunks.iter().copied().map(u32::from_le_bytes).collect()
    }

    fn dst() -> H256 {
        parse("0x3c8a5b1f9e2d47c6a0b3e8f1d2c4b5a69788e7d6c5b4a3928170f6e5d4c3b2a1")
    }

    fn seed() -> H256 {
        parse("0x9f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0")
    }

    fn test_sha256_impl(harness: &ShaderHarness, length: usize) {
        let message = make_message(length);
        let hash: Vec<u8> = harness
            .run(&pad_sha256(&message))
            .into_iter()
            .flat_map(u32::to_be_bytes)
            .collect();
        assert_eq!(hash, sha2::Sha256::digest(&message).as_slice());
    }

    #[test]
    fn test_sha256() {
        let harness = ShaderHarness::new(<sha2::Sha256 as GpuHash>::SHADER, SHA256_MAIN);
        test_sha256_impl(&harness, 0);
        test_sha256_impl(&harness, 1);
        test_sha256_impl(&harness, 3);
        test_sha256_impl(&harness, 32);
        test_sha256_impl(&harness, 55);
        test_sha256_impl(&harness, 56);
        test_sha256_impl(&harness, 63);
        test_sha256_impl(&harness, 64);
        test_sha256_impl(&harness, 65);
        test_sha256_impl(&harness, 119);
        test_sha256_impl(&harness, 120);
        test_sha256_impl(&harness, 128);
        test_sha256_impl(&harness, 200);
        test_sha256_impl(&harness, 1000);
    }

    fn test_keccak256_impl(harness: &ShaderHarness, length: usize) {
        let message = make_message(length);
        let hash: Vec<u8> = harness
            .run(&pad_keccak256(&message))
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(hash, sha3::Keccak256::digest(&message).as_slice());
    }

    #[test]
    fn test_keccak256() {
        let harness = ShaderHarness::new(<sha3::Keccak256 as GpuHash>::SHADER, KECCAK256_MAIN);
        test_keccak256_impl(&harness, 0);
        test_keccak256_impl(&harness, 1);
        test_keccak256_impl(&harness, 3);
        test_keccak256_impl(&harness, 32);
        test_keccak256_impl(&harness, 128);
        test_keccak256_impl(&harness, 135);
        test_keccak256_impl(&harness, 136);
        test_keccak256_impl(&harness, 137);
        test_keccak256_impl(&harness, 271);
        test_keccak256_impl(&harness, 272);
        test_keccak256_impl(&harness, 273);
        test_keccak256_impl(&harness, 1000);
    }

    fn test_proof_of_work_hash_impl<H: Hasher<BS>>(harness: &ShaderHarness, nonce: u64) {
        let mut inputs: Vec<u32> = [dst(), seed()]
            .iter()
            .flat_map(|hash| {
                let (chunks, _) = hash.as_bytes().as_chunks::<4>();
                chunks
                    .iter()
                    .copied()
                    .map(u32::from_be_bytes)
                    .collect::<Vec<u32>>()
            })
            .collect();
        inputs.extend([(nonce >> 32) as u32, nonce as u32]);
        let hash: Vec<u8> = harness
            .run(&inputs)
            .into_iter()
            .flat_map(u32::to_be_bytes)
            .collect();
        assert_eq!(
            H256::from_slice(&hash),
            H::hash_transcript(dst(), &[seed(), utils::encode_u64(nonce)])
        );
    }

    #[test]
    fn test_sha2_proof_of_work_hash() {
        let harness = ShaderHarness::new(<sha2::Sha256 as GpuHash>::SHADER, PROOF_OF_WORK_MAIN);
        test_proof_of_work_hash_impl::<Sha2Hash<BS>>(&harness, 0);
        test_proof_of_work_hash_impl::<Sha2Hash<BS>>(&harness, 1);
        test_proof_of_work_hash_impl::<Sha2Hash<BS>>(&harness, 0x0123456789abcdef);
        test_proof_of_work_hash_impl::<Sha2Hash<BS>>(&harness, u32::MAX as u64);
        test_proof_of_work_hash_impl::<Sha2Hash<BS>>(&harness, 1 << 32);
        test_proof_of_work_hash_impl::<Sha2Hash<BS>>(&harness, u64::MAX);
    }

    #[test]
    fn test_keccak256_proof_of_work_hash() {
        let harness = ShaderHarness::new(<sha3::Keccak256 as GpuHash>::SHADER, PROOF_OF_WORK_MAIN);
        test_proof_of_work_hash_impl::<Keccak256Hash<BS>>(&harness, 0);
        test_proof_of_work_hash_impl::<Keccak256Hash<BS>>(&harness, 1);
        test_proof_of_work_hash_impl::<Keccak256Hash<BS>>(&harness, 0x0123456789abcdef);
        test_proof_of_work_hash_impl::<Keccak256Hash<BS>>(&harness, u32::MAX as u64);
        test_proof_of_work_hash_impl::<Keccak256Hash<BS>>(&harness, 1 << 32);
        test_proof_of_work_hash_impl::<Keccak256Hash<BS>>(&harness, u64::MAX);
    }

    fn test_grind_nonce_impl(grinder: &dyn GpuGrinder, grinding_bits: usize, expected: u64) {
        assert_eq!(
            block_on(grinder.grind_nonce(dst(), seed(), grinding_bits)).unwrap(),
            Some(expected)
        );
    }

    #[test]
    fn test_sha2_grind_nonce() {
        let grinder = block_on(Sha2GpuGrinder::new(Options::default())).unwrap();
        test_grind_nonce_impl(&grinder, 0, 0);
        test_grind_nonce_impl(&grinder, 1, 0);
        test_grind_nonce_impl(&grinder, 4, 39);
        test_grind_nonce_impl(&grinder, 8, 78);
        test_grind_nonce_impl(&grinder, 12, 2101);
        test_grind_nonce_impl(&grinder, 16, 271660);
        test_grind_nonce_impl(&grinder, 20, 1057330);
    }

    #[test]
    fn test_keccak256_grind_nonce() {
        let grinder = block_on(Keccak256GpuGrinder::new(Options::default())).unwrap();
        test_grind_nonce_impl(&grinder, 0, 0);
        test_grind_nonce_impl(&grinder, 1, 1);
        test_grind_nonce_impl(&grinder, 4, 29);
        test_grind_nonce_impl(&grinder, 8, 1499);
        test_grind_nonce_impl(&grinder, 12, 2339);
        test_grind_nonce_impl(&grinder, 16, 32272);
    }

    fn test_grind_nonce_in_range_impl<H: GpuHash>(
        grinder: &GpuGrinderImpl<H>,
        nonces: RangeInclusive<u64>,
        grinding_bits: usize,
        expected: Option<u64>,
    ) {
        assert_eq!(
            block_on(grinder.grind_nonce_in_range(dst(), seed(), grinding_bits, nonces)).unwrap(),
            expected
        );
    }

    #[test]
    fn test_sha2_grind_nonce_in_range() {
        let grinder = block_on(Sha2GpuGrinder::new(Options::default())).unwrap();
        let last = u64::MAX;
        test_grind_nonce_in_range_impl(&grinder, (1 << 32) - 20..=last, 8, Some((1 << 32) + 19));
        test_grind_nonce_in_range_impl(&grinder, (1 << 32) - 20..=last, 10, Some((1 << 32) + 1315));
        test_grind_nonce_in_range_impl(&grinder, last - 2000..=last, 8, Some(last - 1934));
        test_grind_nonce_in_range_impl(&grinder, last - 99..=last, 16, None);
        test_grind_nonce_in_range_impl(&grinder, 1000..=1999, 16, None);
    }

    #[test]
    fn test_keccak256_grind_nonce_in_range() {
        let grinder = block_on(Keccak256GpuGrinder::new(Options::default())).unwrap();
        let last = u64::MAX;
        test_grind_nonce_in_range_impl(&grinder, (1 << 32) - 20..=last, 8, Some((1 << 32) + 8));
        test_grind_nonce_in_range_impl(&grinder, last - 2000..=last, 8, Some(last - 1644));
        test_grind_nonce_in_range_impl(&grinder, last - 99..=last, 16, None);
    }

    #[test]
    fn test_grind_nonce_invalid_grinding_bits() {
        let grinder = block_on(Sha2GpuGrinder::new(Options::default())).unwrap();
        assert!(block_on(grinder.grind_nonce(dst(), seed(), 257)).is_err());
    }

    #[test]
    fn test_grinder_remembers_batch_sizer() {
        let grinder = block_on(Sha2GpuGrinder::new(Options::default())).unwrap();
        block_on(grinder.grind_nonce(dst(), seed(), 16)).unwrap();
        assert_ne!(grinder.batch_sizer(), BatchSizer::new(&Options::default()));
    }

    #[test]
    fn test_grind_nonce_with_options() {
        let options = Options {
            max_gpu_stall_millis: 16,
            initial_batch_size: 1,
            max_batch_size: 100,
        };
        let grinder = block_on(Sha2GpuGrinder::new(options)).unwrap();
        test_grind_nonce_impl(&grinder, 12, 2101);
    }

    #[test]
    fn test_grinder_with_invalid_options() {
        let options = Options {
            initial_batch_size: 0,
            ..Default::default()
        };
        assert!(block_on(Sha2GpuGrinder::new(options)).is_err());
        assert!(block_on(Keccak256GpuGrinder::new(options)).is_err());
    }

    #[test]
    fn test_concurrent_grind_nonce() {
        let grinder: Box<dyn GpuGrinder> =
            Box::new(block_on(Sha2GpuGrinder::new(Options::default())).unwrap());
        let (nonce1, nonce2) = std::thread::scope(|scope| {
            let search1 = scope.spawn(|| block_on(grinder.grind_nonce(dst(), seed(), 16)));
            let search2 = scope.spawn(|| block_on(grinder.grind_nonce(dst(), seed(), 12)));
            (search1.join().unwrap(), search2.join().unwrap())
        });
        assert_eq!(nonce1.unwrap(), Some(271660));
        assert_eq!(nonce2.unwrap(), Some(2101));
    }
}
