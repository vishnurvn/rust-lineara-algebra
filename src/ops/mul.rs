use std::{cmp::min, ops::AddAssign};

use num_traits::Num;
use rayon::{
    ThreadPoolBuilder,
    iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator},
    max_num_threads,
};
use std::marker::{Send, Sync};

use crate::{Mat, errors::MatrixErrors};

/// Find optimal number of threads for a specific output size
/// of matrix
#[inline(always)]
fn get_thread_pool_size(arr_size: usize, ncpu: usize) -> usize {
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

/// GEneral Matrix Matrix multiplication
/// `C = A @ B`. Matrices in the function are specified
/// as lower case to fit coding style `(c = a @ b)`
fn gemm<T: Num + Copy + AddAssign + Send + Sync>(
    a: &Box<[T]>,
    _a_nrows: usize,
    a_ncols: usize,
    b: &Box<[T]>,
    b_nrows: usize,
    b_ncols: usize,
    c: &mut Box<[T]>,
    c_nrows: usize,
    c_ncols: usize,
) {
    let pool = ThreadPoolBuilder::new()
        .num_threads(get_thread_pool_size(c_nrows * c_ncols, max_num_threads()))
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
    });
}

pub fn mul<T: Num + Copy + AddAssign + Send + Sync>(
    a: &Mat<T>,
    b: &Mat<T>,
) -> Result<Mat<T>, MatrixErrors> {
    if a.ncols != b.nrows {
        return Err(MatrixErrors::MismatchedDimensions);
    }

    let mut mat: Mat<T> = Mat::zeros(a.nrows, b.ncols);
    gemm(
        &a.data,
        a.nrows,
        a.ncols,
        &b.data,
        b.nrows,
        b.ncols,
        &mut mat.data,
        mat.nrows,
        mat.ncols,
    );

    return Ok(mat);
}

#[cfg(test)]
mod gemm_tests {
    use crate::{Mat, ops::mul::mul};

    /// Matrix multiply 2 matrices of equal
    /// dimensions
    #[test]
    fn test_nxn_gemm() {
        let mat1 = Mat::<f32>::identity(3);
        let mat2 = Mat::<f32>::identity(3);
        let exp: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

        match mul(&mat1, &mat2) {
            Ok(mat3) => {
                let is_ok = mat3.data.iter().zip(exp.iter()).all(|(a, b)| a == b);
                assert!(is_ok)
            }
            Err(_) => {
                assert!(false)
            }
        }
    }

    /// Matrices of nonsquare dims
    #[test]
    fn test_mxn_gemm() {
        let mat1 = Mat::<f32>::ones(3, 3);
        let mat2 = Mat::<f32>::from_array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let exp = Mat::<f32>::from_array([[9.0, 12.0], [9.0, 12.0], [9.0, 12.0]]);

        match mul(&mat1, &mat2) {
            Ok(res) => {
                assert!(res == exp)
            }
            Err(_) => assert!(false),
        }
    }

    /// Matrices of nonsquare dims
    #[test]
    fn test_nxm_gemm() {
        let mat1 = Mat::<f32>::from_array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let mat2 = Mat::<f32>::ones(3, 3);
        let exp = Mat::<f32>::from_array([[6.0, 6.0, 6.0], [15.0, 15.0, 15.0]]);

        match mul(&mat1, &mat2) {
            Ok(res) => {
                assert!(res == exp)
            }
            Err(_) => assert!(false),
        }
    }
}
