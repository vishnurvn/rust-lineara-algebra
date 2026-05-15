use std::ops::AddAssign;

use crate::{errors::MatrixErrors, types::Mat};
use num_traits::Num;

/// Adds two matrices and returns the result.o
pub fn add<T: Num + Copy + AddAssign>(a: &Mat<T>, b: &Mat<T>) -> Result<Mat<T>, MatrixErrors> {
    if a.nrows != b.nrows {
        return Err(MatrixErrors::MismatchedDimensions);
    }

    if a.ncols != b.ncols {
        return Err(MatrixErrors::MismatchedDimensions);
    }

    let mut mat: Mat<T> = Mat::zeros(a.nrows, b.ncols);

    for i in 0..(mat.nrows * mat.ncols) {
        mat.data[i] = a.data[i] + b.data[i];
    }

    return Ok(mat);
}

/// broadcast add matrix b to a.
/// depth of b should be 1 and depth of a to be >= 1
/// if both depths are 1, use `ops::matrix::add` instead
pub fn broadcast_add<T>(_a: Mat<T>, _b: Mat<T>) -> Mat<T> {
    todo!()
}

#[cfg(test)]
mod tests {
    use crate::{Mat, errors::MatrixErrors, ops::add::add};

    #[test]
    fn test_add() {
        let mat1 = Mat::<f32>::ones(2, 2);
        let mat2 = Mat::<f32>::ones(2, 2);
        let mat3 = add(&mat1, &mat2);
        assert!(mat3.is_ok());

        match mat3 {
            Ok(m) => {
                let mut value_rotten = false;
                for val in m.data {
                    value_rotten = val != 2.0f32;
                }
                assert_eq!(value_rotten, false);
            }
            Err(_) => assert!(false),
        }
    }

    #[test]
    fn test_invalid_adds_mismatch_dims() {
        let mat1 = Mat::<f32>::ones(2, 1);
        let mat2 = Mat::<f32>::ones(2, 2);
        let mat3 = add(&mat1, &mat2);
        match mat3 {
            Ok(_) => assert!(false),
            Err(e) => assert_eq!(e, MatrixErrors::MismatchedDimensions),
        }
    }
}
