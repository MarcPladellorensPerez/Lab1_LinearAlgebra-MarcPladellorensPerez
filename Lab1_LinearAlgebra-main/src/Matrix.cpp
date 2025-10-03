#include "Matrix.hpp"
#include <stdexcept>
#include <limits>
#include <cassert>

// Retorna la matriu identitat de mida n x n
Matrix Matrix::Identity(std::size_t n)
{
    Matrix I(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) I.a[i * n + i] = 1.0; // diagonal a 1
    return I;
}

// Accés a element (i,j) amb referència (modificable)
double& Matrix::At(std::size_t i, std::size_t j)
{
    assert(i < rows && j < cols); // comprovació en mode debug
    return a[i * cols + j];       // indexació en format fila-major
}

// Accés a element (i,j) en mode const (només lectura)
double Matrix::At(std::size_t i, std::size_t j) const
{
    assert(i < rows && j < cols);
    return a[i * cols + j];
}

// Multiplicació Matriu * Vector
Vec Matrix::Multiply(const Vec& x, OpsCounter* op) const
{
    if (cols != x.size()) throw std::invalid_argument("Matrix::Multiply: size mismatch");
    Vec y(rows, 0.0);

    for (std::size_t i = 0; i < rows; ++i) {
        double sum = 0.0;
        bool first = true;
        for (std::size_t k = 0; k < cols; ++k) {
            double v = At(i, k) * x[k];
            if (op) op->IncMul();
            if (first) {
                sum = v;
                first = false;
            }
            else {
                sum += v;
                if (op) op->IncAdd();
            }
        }
        y[i] = sum; // guardem resultat a la posició i
    }
    return y;
}

// Multiplicació Matriu * Matriu
Matrix Matrix::Multiply(const Matrix& B, OpsCounter* op) const
{
    if (cols != B.rows) throw std::invalid_argument("Matrix::Multiply (A*B): size mismatch");
    Matrix C(rows, B.cols, 0.0);

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < B.cols; ++j) {
            double sum = 0.0;
            bool first = true;
            for (std::size_t k = 0; k < cols; ++k) {
                double v = At(i, k) * B.At(k, j);
                if (op) op->IncMul();
                if (first) {
                    sum = v;
                    first = false;
                }
                else {
                    sum += v;
                    if (op) op->IncAdd();
                }
            }
            C.At(i, j) = sum;
        }
    }
    return C;
}
