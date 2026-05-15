#[derive(Debug, PartialEq)]
pub enum MatrixErrors {
    MismatchedDimensions,
    BroadcastError,
}
