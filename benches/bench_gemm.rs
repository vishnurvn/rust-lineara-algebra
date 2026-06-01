use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use onnx_rt::{Mat, ops::mul::mul};

fn gemm_benchmark(size: usize) {
    let a = Mat::<f32>::ones(size, size);
    let b = Mat::<f32>::ones(size, size);
    _ = mul(&a, &b);
}

fn criterion_benchmark(c: &mut Criterion) {
    c.bench_function("gemm 10x10", |b| b.iter(|| gemm_benchmark(black_box(10))));
    c.bench_function("gemm 100x100", |b| {
        b.iter(|| gemm_benchmark(black_box(100)))
    });
    c.bench_function("gemm 1000x1000", |b| {
        b.iter(|| gemm_benchmark(black_box(1000)))
    });
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
