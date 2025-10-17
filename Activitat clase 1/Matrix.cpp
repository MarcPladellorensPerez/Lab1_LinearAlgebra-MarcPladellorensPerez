#include "Matrix.hpp"
#include <stdexcept>

Matrix Matrix::Identity(std::size_t n)
{
    Matrix result(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        result.At(i, i) = 1.0;
    }
    return result;
}

double& Matrix::At(std::size_t i, std::size_t j)
{
    if (i >= rows || j >= cols) {
        throw std::out_of_range("Matrix indices out of range");
    }
    return a[i * cols + j];
}

double Matrix::At(std::size_t i, std::size_t j) const
{
    if (i >= rows || j >= cols) {
        throw std::out_of_range("Matrix indices out of range");
    }
    return a[i * cols + j];
}

Vec Matrix::Multiply(const Vec& x, OpsCounter* op) const
{
    if (cols != x.size()) {
        throw std::invalid_argument("Matrix-Vector multiplication: dimension mismatch");
    }

    Vec result(rows, 0.0);

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            result[i] += At(i, j) * x[j];
            if (op) {
                op->IncMul();
                op->IncAdd();
            }
        }
    }

    return result;
}

Matrix Matrix::Multiply(const Matrix& B, OpsCounter* op) const
{
    if (cols != B.rows) {
        throw std::invalid_argument("Matrix-Matrix multiplication: dimension mismatch");
    }

    Matrix result(rows, B.cols, 0.0);

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < B.cols; ++j) {
            for (std::size_t k = 0; k < cols; ++k) {
                result.At(i, j) += At(i, k) * B.At(k, j);
                if (op) {
                    op->IncMul();
                    op->IncAdd();
                }
            }
        }
    }

    return result;
}

std::size_t MulCost(std::size_t m, std::size_t n, std::size_t p)
{
    return m * n * p;
}

Matrix Multiply3(const Matrix& A, const Matrix& B, const Matrix& C, OpsCounter* op)
{
    if (A.cols != B.rows || B.cols != C.rows) {
        throw std::invalid_argument("A*B*C: dimensions mismatch");
    }

    std::size_t cost_AB_C = MulCost(A.rows, A.cols, B.cols) + MulCost(A.rows, B.cols, C.cols);
    std::size_t cost_A_BC = MulCost(B.rows, B.cols, C.cols) + MulCost(A.rows, A.cols, C.cols);

    if (cost_AB_C <= cost_A_BC) {
        Matrix AB = A.Multiply(B, op);
        return AB.Multiply(C, op);
    }
    else {
        Matrix BC = B.Multiply(C, op);
        return A.Multiply(BC, op);
    }
}