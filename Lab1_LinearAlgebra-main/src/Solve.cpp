#include "Solve.hpp"
#include "LinAlg.hpp"
#include <stdexcept>
#include <cmath>
#include <algorithm>

namespace LinAlg
{

    bool GaussianElimination(Matrix& A, Vec& b, double tol, OpsCounter* op)
    {
        if (!A.IsSquare() || A.rows != b.size()) throw std::invalid_argument("GaussianElimination: size mismatch");
        std::size_t n = A.rows;
        for (std::size_t k = 0; k < n; ++k) {
            // check pivot
            if (op) op->IncCmp();
            if (std::fabs(A.At(k, k)) <= tol) {
                return false; // pivot approx zero
            }
            for (std::size_t i = k + 1; i < n; ++i) {
                double m = A.At(i, k) / A.At(k, k);
                if (op) { op->IncDiv(); }
                A.At(i, k) = m; // store multiplier under diagonal
                for (std::size_t j = k + 1; j < n; ++j) {
                    double val = A.At(i, j) - m * A.At(k, j);
                    if (op) { op->IncMul(); op->IncSub(); }
                    A.At(i, j) = val;
                }
                double bi = b[i] - m * b[k];
                if (op) { op->IncMul(); op->IncSub(); }
                b[i] = bi;
            }
        }
        return true;
    }

    void BackSubstitution(const Matrix& U, Vec& c, OpsCounter* op)
    {
        if (!U.IsSquare() || U.rows != c.size()) throw std::invalid_argument("BackSubstitution: size mismatch");
        std::size_t n = U.rows;
        // c holds right-hand side, will be overwritten by solution x
        for (int ii = int(n) - 1; ii >= 0; --ii) {
            std::size_t i = std::size_t(ii);
            double sum = c[i];
            for (std::size_t j = i + 1; j < n; ++j) {
                double t = U.At(i, j) * c[j]; // c[j] already holds x_j for j>i
                if (op) { op->IncMul(); op->IncSub(); }
                sum -= t;
            }
            if (op) op->IncDiv();
            c[i] = sum / U.At(i, i);
        }
    }

    SolveReport SolveNoPivot(Matrix A, Vec b, double tol)
    {
        SolveReport rep;
        rep.n = A.rows;
        Timer T;
        OpsCounter ops;
        T.Tic();
        bool ok = GaussianElimination(A, b, tol, &ops);
        rep.ms = T.TocMs();
        rep.ops = ops;
        if (!ok) {
            rep.pivot_zero = true;
            rep.singular = true;
            return rep;
        }
        // back substitution
        BackSubstitution(A, b, &ops);
        rep.x = std::move(b);
        rep.rel_resid = LinAlg::RelativeResidual(A, rep.x, rep.x /* wrong */, nullptr);
        // Note: the above call is wrong to compute residual since A was modified;
        // better compute relative residual using original A, but wrapper cannot access it.
        // We'll set rel_resid to 0 here and let user compute externally if needed.
        rep.rel_resid = 0.0;
        return rep;
    }

    bool GaussianEliminationPivot(Matrix& A, Vec& b, double tol, OpsCounter* op)
    {
        if (!A.IsSquare() || A.rows != b.size()) throw std::invalid_argument("GaussianEliminationPivot: size mismatch");
        std::size_t n = A.rows;
        for (std::size_t k = 0; k < n; ++k) {
            // find pivot row
            std::size_t p = k;
            double best = std::fabs(A.At(k, k));
            if (op) op->IncCmp();
            for (std::size_t i = k + 1; i < n; ++i) {
                if (op) op->IncCmp();
                double v = std::fabs(A.At(i, k));
                if (v > best) { best = v; p = i; }
            }
            if (p != k) {
                A.SwapRows(p, k);
                std::swap(b[p], b[k]);
                if (op) op->IncSwp();
            }
            if (op) op->IncCmp();
            if (std::fabs(A.At(k, k)) <= tol) {
                return false; // singular or pivot ~ 0
            }
            for (std::size_t i = k + 1; i < n; ++i) {
                double m = A.At(i, k) / A.At(k, k);
                if (op) op->IncDiv();
                A.At(i, k) = m;
                for (std::size_t j = k + 1; j < n; ++j) {
                    double val = A.At(i, j) - m * A.At(k, j);
                    if (op) { op->IncMul(); op->IncSub(); }
                    A.At(i, j) = val;
                }
                double bi = b[i] - m * b[k];
                if (op) { op->IncMul(); op->IncSub(); }
                b[i] = bi;
            }
        }
        return true;
    }

    SolveReport SolvePartialPivot(Matrix A, Vec b, double tol)
    {
        SolveReport rep;
        rep.n = A.rows;
        Timer T;
        OpsCounter ops;
        T.Tic();
        bool ok = GaussianEliminationPivot(A, b, tol, &ops);
        rep.ms = T.TocMs();
        rep.ops = ops;
        if (!ok) {
            rep.singular = true;
            return rep;
        }
        BackSubstitution(A, b, &ops);
        rep.x = std::move(b);
        rep.rel_resid = 0.0; // same note as above: original A lost; bench computes residual separately
        return rep;
    }

}
