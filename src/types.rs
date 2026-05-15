use std::usize;

use num_traits::Num;

pub struct Mat<T> {
    pub data: Box<[T]>,
    pub nrows: usize,
    pub ncols: usize,
}

impl<T: Num + Copy> PartialEq for Mat<T> {
    fn eq(&self, other: &Self) -> bool {
        if self.nrows != other.nrows {
            return false;
        }

        if self.ncols != other.ncols {
            return false;
        }

        return self.data.iter().zip(other.data.iter()).all(|(a, b)| a == b);
    }

    fn ne(&self, other: &Self) -> bool {
        if self.nrows != other.nrows {
            return true;
        }

        if self.ncols != other.ncols {
            return true;
        }

        return !self.data.iter().zip(other.data.iter()).all(|(a, b)| a == b);
    }
}

impl<T: Num + Copy + PartialEq> Mat<T> {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        let mat = Self {
            data: vec![T::zero(); nrows * ncols].into_boxed_slice(),
            nrows: nrows,
            ncols: ncols,
        };
        return mat;
    }

    pub fn ones(nrows: usize, ncols: usize) -> Self {
        let mat = Self {
            data: vec![T::one(); nrows * ncols].into_boxed_slice(),
            nrows: nrows,
            ncols: ncols,
        };
        return mat;
    }

    pub fn from_array<const NCOLS: usize, const NROWS: usize>(arr: [[T; NCOLS]; NROWS]) -> Self {
        let mut data = Vec::<T>::with_capacity(NROWS * NCOLS);
        for row in arr {
            for val in row {
                data.push(val);
            }
        }
        let mat = Self {
            data: data.into_boxed_slice(),
            nrows: NROWS,
            ncols: NCOLS,
        };

        return mat;
    }

    /// Creates an identity square matrix of a particular size
    pub fn identity(size: usize) -> Self {
        let mut data = vec![T::zero(); size * size];
        for row_idx in 0..size {
            let idx = row_idx * size + row_idx;
            data[idx] = T::one();
        }
        return Self {
            data: data.into_boxed_slice(),
            nrows: size,
            ncols: size,
        };
    }
}

#[cfg(test)]
mod matrix_tests {
    use std::iter::zip;

    use crate::Mat;

    #[test]
    fn test_zeroes() {
        let mat = Mat::<f32>::zeros(2, 2);
        assert_eq!(mat.nrows, 2);
        assert_eq!(mat.ncols, 2);
        assert_eq!(mat.data.len(), 2 * 2 * 1);
        let mut value_rotten = false;
        for val in mat.data {
            value_rotten = val != 0.0f32;
        }
        assert_eq!(value_rotten, false);
    }

    #[test]
    fn test_ones() {
        let mat = Mat::<u32>::ones(2, 2);
        assert_eq!(mat.nrows, 2);
        assert_eq!(mat.ncols, 2);
        assert_eq!(mat.data.len(), 2 * 2 * 1);
        let mut value_rotten = false;
        for val in mat.data {
            value_rotten = val != 1u32;
        }
        assert_eq!(value_rotten, false);
    }

    #[test]
    fn test_matrix_from() {
        // depth, rows, columns
        let arr = [[1, 2, 3], [1, 2, 3], [1, 2, 3]];
        let exp = [1, 2, 3, 1, 2, 3, 1, 2, 3];
        let mat = Mat::from_array(arr);
        assert_eq!(mat.data.len(), 9);

        let mut is_ok = true;
        for (i, j) in zip(exp, mat.data) {
            if i != j {
                is_ok = false;
            }
        }
        assert!(is_ok);
    }

    #[test]
    fn test_identity() {
        let mat1 = Mat::<i32>::identity(2);
        let mat1_exp: [i32; 4] = [1, 0, 0, 1];
        let eq = mat1.data.iter().zip(mat1_exp.iter()).all(|(a, b)| a == b);
        assert!(eq);

        let mat2 = Mat::<f32>::identity(3);
        let mat2_exp: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let eq = mat2.data.iter().zip(mat2_exp.iter()).all(|(a, b)| a == b);
        assert!(eq);
    }

    #[test]
    fn test_matrix_equivalency() {
        let mat1 = Mat::<i32>::from_array([[1, 2, 3], [4, 5, 6]]);
        let mat2 = Mat::<i32>::from_array([[1, 2, 3], [4, 5, 6]]);
        assert!(mat1 == mat2);
    }

    #[test]
    fn test_matrix_false_equivalency() {
        let mat1 = Mat::<f32>::from_array([[f32::NAN, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let mat2 = Mat::<f32>::from_array([[f32::NAN, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert!(mat1 != mat2);
    }

    #[test]
    fn matrix_dim_mismatch() {
        let mat1 = Mat::<f32>::from_array([[f32::NAN, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let mat2 = Mat::<f32>::identity(3);
        assert!(mat1 != mat2);
    }
}
