//! CPU kernels for MoE layers that stay in system RAM, for Windows and other systems without a C++ compiler.
//!
//! Same algorithm, weight formats and exports as `csrc/edama_cpu_moe.cpp`, which documents them.
//! This build has no scalar path: use it only when `edama_cpu_moe_backend_info` reports AVX2 and FMA.

#[cfg(not(target_arch = "x86_64"))]
compile_error!("the Rust kernel needs x86-64 with AVX2, FMA and F16C");

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::arch::x86_64::*;
use std::cell::{RefCell, UnsafeCell};
use std::hint::spin_loop;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread::{self, Thread};

const GROUP: usize = 64;
const TILE_ROWS: usize = 16;
const TOKEN_CHUNK: usize = 16;
const MAX_GROUPS: usize = 128;
const MAX_TOP_K: usize = 32;
const SPINS: usize = 4096;

// ---------------------------------------------------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------------------------------------------------

#[repr(align(64))]
#[derive(Default)]
struct Slot {
    epoch: AtomicU64,
    asleep: AtomicBool,
    worker: OnceLock<Thread>,
}

#[derive(Clone, Copy)]
struct Job {
    call: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    threads: usize,
}

/// Runs one job at a time on up to `slots.len()` threads, the caller included. Workers spin briefly, then sleep.
struct Pool {
    slots: Vec<Slot>,
    one_job: Mutex<()>,
    job: UnsafeCell<Job>,
    remaining: AtomicUsize,
    caller_asleep: AtomicBool,
    done: (Mutex<()>, Condvar),
}

// SAFETY: `job` is written only while no worker is running, and each worker reads it after its epoch has moved.
unsafe impl Sync for Pool {}

unsafe fn call_job<F: Fn(usize, usize)>(ctx: *const (), id: usize, total: usize) {
    (*ctx.cast::<F>())(id, total)
}

impl Pool {
    fn get() -> &'static Pool {
        static POOL: OnceLock<&'static Pool> = OnceLock::new();
        POOL.get_or_init(|| {
            let pool: &'static Pool = Box::leak(Box::new(Pool {
                slots: (0..hardware_threads().min(16))
                    .map(|_| Slot::default())
                    .collect(),
                one_job: Mutex::new(()),
                job: UnsafeCell::new(Job {
                    call: call_job::<fn(usize, usize)>,
                    ctx: std::ptr::null(),
                    threads: 1,
                }),
                remaining: AtomicUsize::new(0),
                caller_asleep: AtomicBool::new(false),
                done: (Mutex::new(()), Condvar::new()),
            }));
            for id in 1..pool.slots.len() {
                let handle = thread::spawn(move || pool.work(id));
                let _ = pool.slots[id].worker.set(handle.thread().clone());
            }
            pool
        })
    }

    fn run<F: Fn(usize, usize) + Sync>(&self, threads: usize, f: &F) {
        let threads = threads.clamp(1, self.slots.len());
        if threads == 1 {
            return f(0, 1);
        }
        let _one_job = self.one_job.lock().unwrap();
        // SAFETY: the previous job has ended, and `f` outlives this one because we wait for `remaining` below.
        unsafe {
            *self.job.get() = Job {
                call: call_job::<F>,
                ctx: std::ptr::from_ref(f).cast(),
                threads,
            }
        };
        self.remaining.store(threads - 1, Relaxed);
        for slot in &self.slots[1..threads] {
            slot.epoch.fetch_add(1, SeqCst);
        }
        for slot in &self.slots[1..threads] {
            if slot.asleep.load(SeqCst) {
                slot.worker.wait().unpark();
            }
        }
        f(0, threads);
        for _ in 0..SPINS {
            if self.remaining.load(Acquire) == 0 {
                return;
            }
            spin_loop();
        }
        let mut guard = self.done.0.lock().unwrap();
        self.caller_asleep.store(true, SeqCst);
        while self.remaining.load(SeqCst) != 0 {
            guard = self.done.1.wait(guard).unwrap();
        }
        self.caller_asleep.store(false, Relaxed);
    }

    fn work(&self, id: usize) {
        let slot = &self.slots[id];
        for seen in 0u64.. {
            let idle = || slot.epoch.load(SeqCst) == seen;
            for _ in 0..SPINS {
                if !idle() {
                    break;
                }
                spin_loop();
            }
            if idle() {
                slot.asleep.store(true, SeqCst);
                while idle() {
                    thread::park();
                }
                slot.asleep.store(false, Relaxed);
            }
            // SAFETY: see `run`.
            unsafe {
                let job = *self.job.get();
                (job.call)(job.ctx, id, job.threads);
            }
            if self.remaining.fetch_sub(1, SeqCst) == 1 && self.caller_asleep.load(SeqCst) {
                let _guard = self.done.0.lock().unwrap();
                self.done.1.notify_one();
            }
        }
    }
}

fn hardware_threads() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get()))
}

/// One or two tokens are limited by RAM bandwidth, so more than 8 threads only adds synchronisation.
fn pick_threads(requested: i32, tokens: usize) -> usize {
    let budget = if requested > 0 {
        requested as usize
    } else {
        (hardware_threads() / 2).max(1)
    };
    let useful = if tokens <= 2 {
        8
    } else {
        (8 + (tokens - 2) * 8 / 6).min(16)
    };
    budget.min(useful)
}

fn parallel_chunks(threads: usize, n: usize, f: impl Fn(Range<usize>) + Sync) {
    Pool::get().run(threads.min(n), &|id, total| {
        f(n * id / total..n * (id + 1) / total)
    });
}

fn parallel_tiles(threads: usize, n: usize, f: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    let grain = (n / (threads * 16)).clamp(1, 16);
    Pool::get().run(threads, &|_, _| loop {
        let begin = next.fetch_add(grain, Relaxed);
        if begin >= n {
            break;
        }
        (begin..(begin + grain).min(n)).for_each(&f);
    });
}

/// A pointer that parallel jobs share. They write disjoint ranges through it.
struct Ptr<T>(*mut T);

impl<T> Clone for Ptr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Ptr<T> {}
// SAFETY: every use in this file splits the memory by thread or by tile.
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}

impl<T> Ptr<T> {
    fn new(ptr: *const T) -> Self {
        Ptr(ptr.cast_mut())
    }

    fn at(self, i: usize) -> *mut T {
        self.0.wrapping_add(i)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Scratch memory, kept per calling thread
// ---------------------------------------------------------------------------------------------------------------------

struct Scratch {
    data: *mut u8,
    capacity: usize,
    used: usize,
}

const fn bytes_for<T>(count: usize) -> usize {
    (count * size_of::<T>() + 63) & !63
}

impl Scratch {
    fn layout(bytes: usize) -> Layout {
        Layout::from_size_align(bytes, 64).unwrap()
    }

    fn reserve(&mut self, bytes: usize) {
        self.used = 0;
        if bytes > self.capacity {
            self.release();
            // SAFETY: `bytes` is not zero here.
            self.data = unsafe { alloc(Self::layout(bytes)) };
            if self.data.is_null() {
                handle_alloc_error(Self::layout(bytes));
            }
            self.capacity = bytes;
        }
    }

    fn take<T>(&mut self, count: usize) -> Ptr<T> {
        let ptr = self.data.wrapping_add(self.used).cast();
        self.used += bytes_for::<T>(count);
        assert!(self.used <= self.capacity);
        Ptr(ptr)
    }

    fn release(&mut self) {
        if self.capacity > 0 {
            // SAFETY: allocated in `reserve` with the same layout.
            unsafe { dealloc(self.data, Self::layout(self.capacity)) };
            self.capacity = 0;
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        self.release();
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = const { RefCell::new(Scratch { data: std::ptr::null_mut(), capacity: 0, used: 0 }) };
}

// ---------------------------------------------------------------------------------------------------------------------
// Weight formats
// ---------------------------------------------------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn widen_u8(src: *const u8) -> __m256i {
    _mm256_cvtepu8_epi32(_mm_loadl_epi64(src.cast()))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, sum) in acc.iter_mut().enumerate() {
            *sum = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8 * k)),
                _mm256_loadu_ps(b.add(i + 8 * k)),
                *sum,
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc[0]);
        i += 8;
    }
    let mut sum = hsum(_mm256_add_ps(
        _mm256_add_ps(acc[0], acc[1]),
        _mm256_add_ps(acc[2], acc[3]),
    ));
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

/// Rearranges each group so that the values of one code plane are contiguous.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn pack_planes<const PLANES: usize>(src: *const f32, groups: usize, dst: *mut f32) {
    let per = GROUP / PLANES;
    for g in 0..groups {
        for c in 0..PLANES {
            for i in 0..per {
                *dst.add(g * GROUP + c * per + i) = *src.add(g * GROUP + i * PLANES + c);
            }
        }
    }
}

unsafe fn load_bf16_scales(src: *const u16, n: usize, dst: *mut f32) {
    for i in 0..n {
        *dst.add(i) = f32::from_bits(u32::from(src.add(i).read_unaligned()) << 16);
    }
}

/// `block` multiplies NR consecutive weight rows with NT activation vectors; `out[t][r]` receives the results.
trait Format {
    type Elem: Copy;
    const ROW_BYTES_PER_GROUP: usize;
    const HAS_BIAS: bool;
    const HAS_GAIN: bool;

    unsafe fn load_scales(src: *const u16, n: usize, dst: *mut f32);
    unsafe fn pack(
        x: *const f32,
        groups: usize,
        dst: *mut Self::Elem,
        bias: *mut f32,
        gain: *mut f32,
    );
    unsafe fn block<const NR: usize, const NT: usize>(
        w: *const u8,
        stride: usize,
        sc: *const f32,
        groups: usize,
        x: &[*const Self::Elem],
        out: &[*mut f32],
    );
}

struct TernaryF32;

impl Format for TernaryF32 {
    type Elem = f32;
    const ROW_BYTES_PER_GROUP: usize = 16;
    const HAS_BIAS: bool = false;
    const HAS_GAIN: bool = false;

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn load_scales(src: *const u16, n: usize, dst: *mut f32) {
        let mut half = [0u16; 8];
        for i in (0..n).step_by(8) {
            let count = (n - i).min(8);
            std::ptr::copy_nonoverlapping(src.add(i), half.as_mut_ptr(), count);
            let mut full = [0f32; 8];
            _mm256_storeu_ps(
                full.as_mut_ptr(),
                _mm256_cvtph_ps(_mm_loadu_si128(half.as_ptr().cast())),
            );
            std::ptr::copy_nonoverlapping(full.as_ptr(), dst.add(i), count);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn pack(x: *const f32, groups: usize, dst: *mut f32, _bias: *mut f32, _gain: *mut f32) {
        pack_planes::<4>(x, groups, dst);
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn block<const NR: usize, const NT: usize>(
        w: *const u8,
        stride: usize,
        sc: *const f32,
        groups: usize,
        x: &[*const f32],
        out: &[*mut f32],
    ) {
        // vpermilps reads the low 2 bits of each lane, so a scaled {-1, 0, +1} table replaces expand, convert and multiply.
        let table = _mm256_setr_ps(-1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0);
        let mut lo_acc = [[_mm256_setzero_ps(); NT]; NR];
        let mut hi_acc = [[_mm256_setzero_ps(); NT]; NR];
        for g in 0..groups {
            for r in 0..NR {
                let scaled = _mm256_mul_ps(table, _mm256_set1_ps(*sc.add(r * MAX_GROUPS + g)));
                let mut lo = widen_u8(w.add(r * stride + g * 16));
                let mut hi = widen_u8(w.add(r * stride + g * 16 + 8));
                for c in 0..4 {
                    let w_lo = _mm256_permutevar_ps(scaled, lo);
                    let w_hi = _mm256_permutevar_ps(scaled, hi);
                    for t in 0..NT {
                        let v = x.get_unchecked(t).add(g * GROUP + c * 16);
                        lo_acc[r][t] = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(v), lo_acc[r][t]);
                        hi_acc[r][t] =
                            _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(v.add(8)), hi_acc[r][t]);
                    }
                    lo = _mm256_srli_epi32::<2>(lo);
                    hi = _mm256_srli_epi32::<2>(hi);
                }
            }
        }
        for r in 0..NR {
            for t in 0..NT {
                *out.get_unchecked(t).add(r) = hsum(_mm256_add_ps(lo_acc[r][t], hi_acc[r][t]));
            }
        }
    }
}

struct Int4F32;

impl Format for Int4F32 {
    type Elem = f32;
    const ROW_BYTES_PER_GROUP: usize = 32;
    const HAS_BIAS: bool = true;
    const HAS_GAIN: bool = false;

    unsafe fn load_scales(src: *const u16, n: usize, dst: *mut f32) {
        load_bf16_scales(src, n, dst);
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn pack(x: *const f32, groups: usize, dst: *mut f32, bias: *mut f32, _gain: *mut f32) {
        pack_planes::<2>(x, groups, dst);
        for g in 0..groups {
            let sum: f32 = (0..GROUP).map(|i| *x.add(g * GROUP + i)).sum();
            *bias.add(g) = -8.0 * sum;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn block<const NR: usize, const NT: usize>(
        w: *const u8,
        stride: usize,
        sc: *const f32,
        groups: usize,
        x: &[*const f32],
        out: &[*mut f32],
    ) {
        let low = _mm256_set1_epi32(15);
        let mut acc = [[_mm256_setzero_ps(); NT]; NR];
        for g in 0..groups {
            for r in 0..NR {
                let mut sum = [_mm256_setzero_ps(); NT];
                for h in 0..4 {
                    let codes = widen_u8(w.add(r * stride + g * 32 + h * 8));
                    let even = _mm256_cvtepi32_ps(_mm256_and_si256(codes, low));
                    let odd = _mm256_cvtepi32_ps(_mm256_srli_epi32::<4>(codes));
                    for t in 0..NT {
                        let v = x.get_unchecked(t).add(g * GROUP + h * 8);
                        sum[t] = _mm256_fmadd_ps(even, _mm256_loadu_ps(v), sum[t]);
                        sum[t] = _mm256_fmadd_ps(odd, _mm256_loadu_ps(v.add(32)), sum[t]);
                    }
                }
                let scale = _mm256_set1_ps(*sc.add(r * MAX_GROUPS + g));
                for t in 0..NT {
                    acc[r][t] = _mm256_fmadd_ps(sum[t], scale, acc[r][t]);
                }
            }
        }
        for r in 0..NR {
            for t in 0..NT {
                *out.get_unchecked(t).add(r) = hsum(acc[r][t]);
            }
        }
    }
}

/// W4A8 defines activations as per-token dynamic INT8, so the group sums are exact integer dot products.
struct Int4A8;

impl Format for Int4A8 {
    type Elem = i8;
    const ROW_BYTES_PER_GROUP: usize = 32;
    const HAS_BIAS: bool = true;
    const HAS_GAIN: bool = true;

    unsafe fn load_scales(src: *const u16, n: usize, dst: *mut f32) {
        load_bf16_scales(src, n, dst);
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn pack(x: *const f32, groups: usize, dst: *mut i8, bias: *mut f32, gain: *mut f32) {
        let mut peak = 0f32;
        for i in 0..groups * GROUP {
            peak = peak.max((*x.add(i)).abs());
        }
        let step = (peak / 127.0).max(1e-12);
        let inverse = 1.0 / step;
        *gain = step;
        for g in 0..groups {
            let mut sum = 0i32;
            for i in 0..32 {
                for plane in 0..2 {
                    let value = *x.add(g * GROUP + 2 * i + plane) * inverse;
                    let code: i32 = value
                        .clamp(-127.0, 127.0)
                        .round_ties_even()
                        .to_int_unchecked();
                    *dst.add(g * GROUP + 32 * plane + i) = code as i8;
                    sum += code;
                }
            }
            *bias.add(g) = -8.0 * sum as f32;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn block<const NR: usize, const NT: usize>(
        w: *const u8,
        stride: usize,
        sc: *const f32,
        groups: usize,
        x: &[*const i8],
        out: &[*mut f32],
    ) {
        let low = _mm256_set1_epi8(15);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [[_mm256_setzero_ps(); NT]; NR];
        for g in 0..groups {
            for r in 0..NR {
                let codes = _mm256_loadu_si256(w.add(r * stride + g * 32).cast());
                let even = _mm256_and_si256(codes, low);
                let odd = _mm256_and_si256(_mm256_srli_epi16::<4>(codes), low);
                let scale = _mm256_set1_ps(*sc.add(r * MAX_GROUPS + g));
                for t in 0..NT {
                    let v: *const __m256i = x.get_unchecked(t).add(g * GROUP).cast();
                    // |pair sum| <= 2 * 2 * 15 * 127, far from the 16-bit limit.
                    let pairs = _mm256_add_epi16(
                        _mm256_maddubs_epi16(even, _mm256_loadu_si256(v)),
                        _mm256_maddubs_epi16(odd, _mm256_loadu_si256(v.add(1))),
                    );
                    acc[r][t] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones)),
                        scale,
                        acc[r][t],
                    );
                }
            }
        }
        for r in 0..NR {
            for t in 0..NT {
                *out.get_unchecked(t).add(r) = hsum(acc[r][t]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------------------------------------------------

/// Multiplies TILE_ROWS weight rows with the activation vectors `x`; `out[t]` receives the rows of token `t`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn multiply_tile<F: Format>(
    w: *const u8,
    scales: *const u16,
    groups: usize,
    x: &[*const F::Elem],
    bias: &[*const f32],
    gain: &[f32],
    out: &[*mut f32],
) {
    let mut sc = MaybeUninit::<[f32; TILE_ROWS * MAX_GROUPS]>::uninit();
    let sc: *mut f32 = sc.as_mut_ptr().cast();
    for r in 0..TILE_ROWS {
        F::load_scales(scales.add(r * groups), groups, sc.add(r * MAX_GROUPS));
    }
    let stride = groups * F::ROW_BYTES_PER_GROUP;
    let mut t = 0;
    while t < x.len() {
        // 4 tokens x 1 row, 2 x 2 or 1 x 4: the accumulators always fit the register file.
        let width = match x.len() - t {
            4.. => 4,
            2 | 3 => 2,
            _ => 1,
        };
        let vecs = &x[t..t + width];
        for r in (0..TILE_ROWS).step_by(4 / width) {
            let mut to = [std::ptr::null_mut(); 4];
            for i in 0..width {
                to[i] = out[t + i].add(r);
            }
            let (w, sc) = (w.add(r * stride), sc.add(r * MAX_GROUPS));
            match width {
                4 => F::block::<1, 4>(w, stride, sc, groups, vecs, &to),
                2 => F::block::<2, 2>(w, stride, sc, groups, vecs, &to),
                _ => F::block::<4, 1>(w, stride, sc, groups, vecs, &to),
            }
        }
        t += width;
    }
    if F::HAS_BIAS {
        for i in 0..x.len() {
            let gain = if F::HAS_GAIN { gain[i] } else { 1.0 };
            for r in 0..TILE_ROWS {
                let value = out[i].add(r);
                *value = (*value + dot(sc.add(r * MAX_GROUPS), bias[i], groups)) * gain;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn activate(v: *mut f32, relu2: bool) {
    for value in std::slice::from_raw_parts_mut(v, TILE_ROWS) {
        *value = if relu2 {
            let u = value.max(0.0);
            u * u
        } else {
            *value / (1.0 + (-*value).exp())
        };
    }
}

#[derive(Clone, Copy)]
struct Route {
    expert: usize,
    token: usize,
    weight: f32,
}

#[derive(Clone, Copy)]
struct Run {
    expert: usize,
    first: usize,
    count: usize,
}

/// Activation vectors in the element type of the format, with the per-group offset correction and the A8 step size.
struct Packed<E> {
    data: Ptr<E>,
    bias: Ptr<f32>,
    gain: Ptr<f32>,
}

impl<E> Packed<E> {
    fn size(rows: usize, width: usize) -> usize {
        bytes_for::<E>(rows * width)
            + bytes_for::<f32>(rows * (width / GROUP))
            + bytes_for::<f32>(rows)
    }

    fn take(scratch: &mut Scratch, rows: usize, width: usize) -> Self {
        Packed {
            data: scratch.take(rows * width),
            bias: scratch.take(rows * (width / GROUP)),
            gain: scratch.take(rows),
        }
    }
}

struct Dims {
    t: usize,
    k: usize,
    m: usize,
    e: usize,
    top_k: usize,
}

struct Matrix {
    codes: Ptr<u8>,
    scales: Ptr<u16>,
    rows: usize,
    groups: usize,
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn pack_rows<F: Format>(
    threads: usize,
    src: Ptr<f32>,
    rows: usize,
    width: usize,
    dst: &Packed<F::Elem>,
) {
    let (groups, data, bias, gain) = (width / GROUP, dst.data, dst.bias, dst.gain);
    parallel_chunks(if rows >= 16 { threads } else { 1 }, rows, |range| {
        for i in range {
            F::pack(
                src.at(i * width),
                groups,
                data.at(i * width),
                bias.at(i * groups),
                gain.at(i),
            );
        }
    });
}

/// Row `s` of `dst` receives the product of route `s`, whose activation vector is row `source(s)` of `input`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn multiply<F: Format>(
    threads: usize,
    matrix: &Matrix,
    runs: &[Run],
    input: &Packed<F::Elem>,
    source: impl Fn(usize) -> usize + Sync,
    dst: Ptr<f32>,
    act: Option<bool>,
) {
    let (rows, groups) = (matrix.rows, matrix.groups);
    let (codes, scales) = (matrix.codes, matrix.scales);
    let (data, bias, gain) = (input.data, input.bias, input.gain);
    let tiles = rows / TILE_ROWS;
    parallel_tiles(threads, runs.len() * tiles, |i| {
        let run = runs[i / tiles];
        let row = (i % tiles) * TILE_ROWS;
        let base = (run.expert * rows + row) * groups;
        for first in (run.first..run.first + run.count).step_by(TOKEN_CHUNK) {
            let n = (run.first + run.count - first).min(TOKEN_CHUNK);
            let mut x = [std::ptr::null::<F::Elem>(); TOKEN_CHUNK];
            let mut offsets = [std::ptr::null::<f32>(); TOKEN_CHUNK];
            let mut steps = [1f32; TOKEN_CHUNK];
            let mut to = [std::ptr::null_mut::<f32>(); TOKEN_CHUNK];
            for j in 0..n {
                let src = source(first + j);
                x[j] = data.at(src * groups * GROUP);
                offsets[j] = bias.at(src * groups);
                if F::HAS_GAIN {
                    steps[j] = *gain.at(src);
                }
                to[j] = dst.at((first + j) * rows + row);
            }
            let w = codes.at(base * F::ROW_BYTES_PER_GROUP);
            multiply_tile::<F>(
                w,
                scales.at(base),
                groups,
                &x[..n],
                &offsets[..n],
                &steps[..n],
                &to[..n],
            );
            if let Some(relu2) = act {
                for &v in &to[..n] {
                    activate(v, relu2);
                }
            }
        }
    });
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn moe_forward<F: Format>(
    scratch: &mut Scratch,
    x: *const f32,
    top_k_idx: *const i32,
    top_k_w: *const f32,
    up: (*const u8, *const u16),
    down: (*const u8, *const u16),
    out: *mut f32,
    dims: &Dims,
    relu2: bool,
    requested_threads: i32,
) {
    let &Dims {
        t: tokens,
        k,
        m,
        e,
        top_k,
    } = dims;
    std::ptr::write_bytes(out, 0, tokens * k);
    let slots = tokens * top_k;
    scratch.reserve(
        bytes_for::<Route>(slots)
            + bytes_for::<Run>(slots)
            + Packed::<F::Elem>::size(tokens, k)
            + Packed::<F::Elem>::size(slots, m)
            + bytes_for::<f32>(slots * m)
            + bytes_for::<f32>(slots * k),
    );

    let routes = scratch.take::<Route>(slots);
    let mut count = 0;
    for s in 0..slots {
        let expert = *top_k_idx.add(s);
        if expert >= 0 && (expert as usize) < e {
            routes.at(count).write(Route {
                expert: expert as usize,
                token: s / top_k,
                weight: *top_k_w.add(s),
            });
            count += 1;
        }
    }
    if count == 0 {
        return;
    }
    let routes = std::slice::from_raw_parts_mut(routes.at(0), count);
    routes.sort_by_key(|r| r.expert);
    let routes = &*routes;
    let runs = scratch.take::<Run>(slots);
    let mut n_runs = 0;
    for s in 0..count {
        if s == 0 || routes[s].expert != routes[s - 1].expert {
            runs.at(n_runs).write(Run {
                expert: routes[s].expert,
                first: s,
                count: 0,
            });
            n_runs += 1;
        }
        (*runs.at(n_runs - 1)).count += 1;
    }
    let runs = std::slice::from_raw_parts(runs.at(0), n_runs);

    let threads = pick_threads(requested_threads, tokens);
    let px = Packed::<F::Elem>::take(scratch, tokens, k);
    let hidden = scratch.take::<f32>(slots * m);
    let ph = Packed::<F::Elem>::take(scratch, slots, m);
    let y = scratch.take::<f32>(slots * k);
    let up = Matrix {
        codes: Ptr::new(up.0),
        scales: Ptr::new(up.1),
        rows: m,
        groups: k / GROUP,
    };
    let down = Matrix {
        codes: Ptr::new(down.0),
        scales: Ptr::new(down.1),
        rows: k,
        groups: m / GROUP,
    };

    pack_rows::<F>(threads, Ptr::new(x), tokens, k, &px);
    multiply::<F>(
        threads,
        &up,
        runs,
        &px,
        |s| routes[s].token,
        hidden,
        Some(relu2),
    );
    pack_rows::<F>(threads, hidden, count, m, &ph);
    multiply::<F>(threads, &down, runs, &ph, |s| s, y, None);

    let out = Ptr(out);
    parallel_chunks(if count >= 64 { threads } else { 1 }, k / GROUP, |range| {
        let len = range.len() * GROUP;
        for (s, route) in routes.iter().enumerate() {
            let src = std::slice::from_raw_parts(y.at(s * k + range.start * GROUP), len);
            let dst =
                std::slice::from_raw_parts_mut(out.at(route.token * k + range.start * GROUP), len);
            for (d, v) in dst.iter_mut().zip(src) {
                *d += v * route.weight;
            }
        }
    });
}

/// Keeps the top_k experts by score + bias, weighted by their plain score.
fn select_experts(
    scores: &[f32],
    bias: &[f32],
    normalize: bool,
    scale: f32,
    idx: &mut [i32],
    w: &mut [f32],
) {
    let top_k = idx.len();
    let mut best = [f32::NEG_INFINITY; MAX_TOP_K];
    idx.fill(0);
    w.fill(0.0);
    for (e, (&score, &offset)) in scores.iter().zip(bias).enumerate() {
        let choice = score + offset;
        if choice > best[top_k - 1] {
            let at = best[..top_k].partition_point(|&b| b >= choice);
            best.copy_within(at..top_k - 1, at + 1);
            idx.copy_within(at..top_k - 1, at + 1);
            w.copy_within(at..top_k - 1, at + 1);
            best[at] = choice;
            idx[at] = e as i32;
            w[at] = score;
        }
    }
    let total = if normalize {
        1e-20 + w.iter().sum::<f32>()
    } else {
        1.0
    };
    for value in w {
        *value = *value / total * scale;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn score_experts(
    x: Ptr<f32>,
    gate: Ptr<f32>,
    k: usize,
    e: usize,
    scores: Ptr<f32>,
    range: Range<usize>,
) {
    for i in range {
        let logit = dot(x.at(i / e * k), gate.at(i % e * k), k);
        *scores.at(i) = 1.0 / (1.0 + (-logit).exp());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Exports. SAFETY for all of them: the pointers must cover the sizes given, and the CPU must have AVX2, FMA and F16C.
// ---------------------------------------------------------------------------------------------------------------------

/// Bit 0: worker pool, bit 1: AVX2+FMA, bit 2: Rust build.
#[no_mangle]
pub extern "C" fn edama_cpu_moe_backend_info() -> i32 {
    let simd = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    1 | 4 | if simd { 2 } else { 0 }
}

/// The model's router for a single expert group: scores are sigmoid(gate * x).
#[no_mangle]
pub unsafe extern "C" fn edama_cpu_moe_route_f32(
    x: *const f32,
    gate: *const f32,
    bias: *const f32,
    t: i32,
    k: i32,
    e: i32,
    top_k: i32,
    normalize: i32,
    scale: f32,
    out_idx: *mut i32,
    out_w: *mut f32,
    num_threads: i32,
) {
    if t <= 0 || k <= 0 || top_k <= 0 || top_k as usize > MAX_TOP_K || e < top_k {
        return;
    }
    let (t, k, e, top_k) = (t as usize, k as usize, e as usize, top_k as usize);
    SCRATCH.with_borrow_mut(|scratch| {
        scratch.reserve(bytes_for::<f32>(t * e));
        let scores = scratch.take::<f32>(t * e);
        let (x, gate) = (Ptr::new(x), Ptr::new(gate));
        parallel_chunks(pick_threads(num_threads, t), t * e, |range| {
            score_experts(x, gate, k, e, scores, range)
        });
        let bias = std::slice::from_raw_parts(bias, e);
        for row in 0..t {
            select_experts(
                std::slice::from_raw_parts(scores.at(row * e), e),
                bias,
                normalize != 0,
                scale,
                std::slice::from_raw_parts_mut(out_idx.add(row * top_k), top_k),
                std::slice::from_raw_parts_mut(out_w.add(row * top_k), top_k),
            );
        }
    });
}

fn checked_dims(t: i32, k: i32, m: i32, e: i32, top_k: i32) -> Option<Dims> {
    let limit = (MAX_GROUPS * GROUP) as i32;
    let ok = t > 0
        && e > 0
        && top_k > 0
        && (1..=limit).contains(&k)
        && (1..=limit).contains(&m)
        && (k | m) % GROUP as i32 == 0;
    ok.then_some(Dims {
        t: t as usize,
        k: k as usize,
        m: m as usize,
        e: e as usize,
        top_k: top_k as usize,
    })
}

#[no_mangle]
pub unsafe extern "C" fn edama_cpu_moe_ternary_f32(
    x: *const f32,
    top_k_idx: *const i32,
    top_k_w: *const f32,
    up_q2: *const u8,
    up_scales_fp16: *const u16,
    down_q2: *const u8,
    down_scales_fp16: *const u16,
    out: *mut f32,
    t: i32,
    k: i32,
    m: i32,
    e: i32,
    top_k: i32,
    is_relu2: i32,
    num_threads: i32,
) {
    if let Some(dims) = checked_dims(t, k, m, e, top_k) {
        SCRATCH.with_borrow_mut(|scratch| {
            let (up, down) = ((up_q2, up_scales_fp16), (down_q2, down_scales_fp16));
            moe_forward::<TernaryF32>(
                scratch,
                x,
                top_k_idx,
                top_k_w,
                up,
                down,
                out,
                &dims,
                is_relu2 != 0,
                num_threads,
            );
        });
    }
}

#[no_mangle]
pub unsafe extern "C" fn edama_cpu_moe_int4_f32(
    x: *const f32,
    top_k_idx: *const i32,
    top_k_w: *const f32,
    up_packed: *const u8,
    up_scales_bf16: *const u16,
    down_packed: *const u8,
    down_scales_bf16: *const u16,
    out: *mut f32,
    t: i32,
    k: i32,
    m: i32,
    e: i32,
    top_k: i32,
    is_relu2: i32,
    is_w4a8: i32,
    num_threads: i32,
) {
    if let Some(dims) = checked_dims(t, k, m, e, top_k) {
        SCRATCH.with_borrow_mut(|scratch| {
            let (up, down) = ((up_packed, up_scales_bf16), (down_packed, down_scales_bf16));
            let forward = if is_w4a8 != 0 {
                moe_forward::<Int4A8>
            } else {
                moe_forward::<Int4F32>
            };
            forward(
                scratch,
                x,
                top_k_idx,
                top_k_w,
                up,
                down,
                out,
                &dims,
                is_relu2 != 0,
                num_threads,
            );
        });
    }
}
