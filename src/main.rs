use std::{cmp::min, ops::AddAssign, time::Instant};

use num_traits::Num;
use onnx_rt::Mat;
use rayon::{
    ThreadPoolBuilder,
    iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator},
    max_num_threads,
};

fn gemm<T: Num + Copy + AddAssign + Send + Sync>(
    a: &Box<[T]>,
    _a_nrows: usize,
    a_ncols: usize,
    b: &Box<[T]>,
    b_nrows: usize,
    b_ncols: usize,
    c: &mut Box<[T]>,
    num_threads: usize,
) {
    let pool = ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .unwrap();
    pool.install(|| {
        c.par_iter_mut().enumerate().for_each(|(i, e)| {
            let a_op = i / b_ncols;
            let b_op = i % b_ncols;
            for j in 0..b_nrows {
                let a_i = j + a_op * a_ncols;
                let b_i = j * b_ncols + b_op;
                *e += a[a_i] * b[b_i];
            }
        });
    })
}

#[inline(always)]
fn get_available_threads(arr_size: usize, ncpu: usize) -> usize {
    match arr_size {
        x if x < 262144 => 1,
        x if x < 1124864 => min(ncpu, 6),
        x if x < 7880599 => min(ncpu, 12),
        x if x < 17173512 => min(ncpu, 16),
        x if x < 33386248 => min(ncpu, 20),
        x if x < 57066625 => min(ncpu, 24),
        x if x < 91733851 => min(ncpu, 32),
        x if x < 265847707 => min(ncpu, 40),
        x if x < 458314011 => min(ncpu, 48),
        x if x < 729000000 => min(ncpu, 56),
        _ => ncpu,
    }
}

fn main() {
    let ndim = 1000;
    let a = Mat::<f32>::ones(ndim, ndim);
    let b = Mat::<f32>::ones(ndim, ndim);

    let ncpus = max_num_threads();
    let nthreads = get_available_threads(ndim * ndim, ncpus);

    let mut mean_ts = 0.0f32;
    let num_iter = 21;
    for i in 1..num_iter {
        let mut c = Mat::<f32>::zeros(ndim, ndim);
        let st = Instant::now();
        gemm(
            &a.data,
            a.nrows,
            a.ncols,
            &b.data,
            b.nrows,
            b.ncols,
            &mut c.data,
            nthreads,
        );
        let en = Instant::now();
        let ts = (en - st).as_secs_f32() * 1000.0;

        let n = i as f32;
        mean_ts = mean_ts * (n - 1.0f32) / n + ts / n;
        println!("{}/{} took {}[ms]", i, num_iter, ts);
    }
    println!(
        "Mean time: {}[ms] & {} number of threads",
        mean_ts, nthreads
    );
}
