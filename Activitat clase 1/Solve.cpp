#include "Solve.hpp"
#include "LinAlg.hpp"
#include <stdexcept>
#include <cmath>
#include <algorithm>

namespace LinAlg
{

    bool GaussianElimination(Matrix& A, Vec& b, double tol, OpsCounter* op)
    {
        std::size_t n = A.rows;

        for (std::size_t k = 0; k < n; ++k) {
            if (std::abs(A.At(k, k)) <= tol) {
                return false;
            }

            for (std::size_t i = k + 1; i < n; ++i) {
                double factor = A.At(i, k) / A.At(k, k);
                if (op) op->IncDiv();

                A.At(i, k) = factor;

                for (std::size_t j = k + 1; j < n; ++j) {
                    A.At(i, j) -= factor * A.At(k, j);
                    if (op) {
                        op->IncMul();
                        op->IncSub();
                    }
                }

                b[i] -= factor * b[k];
                if (op) {
                    op->IncMul();
                    op->IncSub();
                }
            }
        }

        return true;
    }

    void BackSubstitution(const Matrix& U, Vec& c, OpsCounter* op)
    {
        std::size_t n = U.rows;

        for (int i = n - 1; i >= 0; --i) {
            double sum = 0.0;
            for (std::size_t j = i + 1; j < n; ++j) {
                sum += U.At(i, j) * c[j];
                if (op) {
                    op->IncMul();
                    op->IncAdd();
                }
            }

            c[i] = (c[i] - sum) / U.At(i, i);
            if (op) {
                op->IncSub();
                op->IncDiv();
            }
        }
    }

    SolveReport SolveNoPivot(Matrix A, Vec b, double tol)
    {
        SolveReport report;
        report.n = A.rows;
        Timer timer;
        timer.Tic();

        if (!A.IsSquare() || A.rows != b.size()) {
            throw std::invalid_argument("SolveNoPivot: matrix must be square and dimensions must match");
        }

        bool success = GaussianElimination(A, b, tol, &report.ops);
        if (!success) {
            report.pivot_zero = true;
            report.ms = timer.TocMs();
            return report;
        }

        BackSubstitution(A, b, &report.ops);
        report.x = b;
        report.ms = timer.TocMs();

        Matrix A_original = A;
        Vec b_original = b;
        report.rel_resid = RelativeResidual(A_original, report.x, b_original, nullptr);

        return report;
    }

    bool GaussianEliminationPivot(Matrix& A, Vec& b, double tol, OpsCounter* op)
    {
        std::size_t n = A.rows;

        for (std::size_t k = 0; k < n; ++k) {
            std::size_t pivot_row = k;
            double max_val = std::abs(A.At(k, k));

            for (std::size_t i = k + 1; i < n; ++i) {
                double abs_val = std::abs(A.At(i, k));
                if (op) op->IncCmp();
                if (abs_val > max_val) {
                    max_val = abs_val;
                    pivot_row = i;
                }
            }

            if (max_val <= tol) {
                return false;
            }

            if (pivot_row != k) {
                A.SwapRows(k, pivot_row);
                std::swap(b[k], b[pivot_row]);
                if (op) op->IncSwp(2);
            }

            for (std::size_t i = k + 1; i < n; ++i) {
                double factor = A.At(i, k) / A.At(k, k);
                if (op) op->IncDiv();

                A.At(i, k) = factor;

                for (std::size_t j = k + 1; j < n; ++j) {
                    A.At(i, j) -= factor * A.At(k, j);
                    if (op) {
                        op->IncMul();
                        op->IncSub();
                    }
                }

                b[i] -= factor * b[k];
                if (op) {
                    op->IncMul();
                    op->IncSub();
                }
            }
        }

        return true;
    }

    SolveReport SolvePartialPivot(Matrix A, Vec b, double tol)
    {
        SolveReport report;
        report.n = A.rows;
        Timer timer;
        timer.Tic();

        if (!A.IsSquare() || A.rows != b.size()) {
            throw std::invalid_argument("SolvePartialPivot: matrix must be square and dimensions must match");
        }

        bool success = GaussianEliminationPivot(A, b, tol, &report.ops);
        if (!success) {
            report.singular = true;
            report.ms = timer.TocMs();
            return report;
        }

        BackSubstitution(A, b, &report.ops);
        report.x = b;
        report.ms = timer.TocMs();

        Matrix A_original = A;
        Vec b_original = b;
        report.rel_resid = RelativeResidual(A_original, report.x, b_original, nullptr);

        return report;
    }

    SolveReport SolvePivotAugmented(Matrix Ab, double tol)
    {
        SolveReport report;
        Timer timer;
        timer.Tic();

        if (Ab.rows == 0 || Ab.cols != Ab.rows + 1) {
            throw std::invalid_argument("SolvePivotAugmented: Ab must be n x (n+1)");
        }

        std::size_t n = Ab.rows;
        report.n = n;

        Matrix A_original(n, n);
        Vec b_original(n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                A_original.At(i, j) = Ab.At(i, j);
            }
            b_original[i] = Ab.At(i, n);
        }

        for (std::size_t k = 0; k < n; ++k) {
            std::size_t pivot_row = k;
            double max_val = std::abs(Ab.At(k, k));

            for (std::size_t i = k + 1; i < n; ++i) {
                double abs_val = std::abs(Ab.At(i, k));
                report.ops.IncCmp();
                if (abs_val > max_val) {
                    max_val = abs_val;
                    pivot_row = i;
                }
            }

            if (max_val <= tol) {
                report.singular = true;
                report.ms = timer.TocMs();
                return report;
            }

            if (pivot_row != k) {
                for (std::size_t j = 0; j < n + 1; ++j) {
                    std::swap(Ab.At(k, j), Ab.At(pivot_row, j));
                }
                report.ops.IncSwp();
            }

            for (std::size_t i = k + 1; i < n; ++i) {
                double factor = Ab.At(i, k) / Ab.At(k, k);
                report.ops.IncDiv();

                for (std::size_t j = k + 1; j < n + 1; ++j) {
                    Ab.At(i, j) -= factor * Ab.At(k, j);
                    report.ops.IncMul();
                    report.ops.IncSub();
                }
            }
        }

        for (int i = n - 1; i >= 0; --i) {
            double sum = 0.0;
            for (std::size_t j = i + 1; j < n; ++j) {
                sum += Ab.At(i, j) * Ab.At(j, n);
                report.ops.IncMul();
                report.ops.IncAdd();
            }
            Ab.At(i, n) = (Ab.At(i, n) - sum) / Ab.At(i, i);
            report.ops.IncSub();
            report.ops.IncDiv();
        }

        report.x.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            report.x[i] = Ab.At(i, n);
        }

        report.ms = timer.TocMs();
        report.rel_resid = RelativeResidual(A_original, report.x, b_original, nullptr);

        // Exercici 2 B
        // El temps és una mica més baix perquè en aquest cas treballem sobre una sola matriu
        // i no sobre A i b per separat, així s’aprofita millor la memòria cau.

        return report;
    }
}