#include "LinAlg.hpp"
#include <cmath>
#include <stdexcept>

namespace LinAlg
{
    // Calcula la norma L2 d’un vector: sqrt(sum(v[i]^2))
    double L2Norm(const Vec& v, OpsCounter* op)
    {
        double s = 0.0;
        for (std::size_t i = 0; i < v.size(); ++i) {
            double t = v[i] * v[i];  // v[i]^2
            if (op) op->IncMul();    // comptem multiplicació
            s += t;
            if (op && i + 1 < v.size()) op->IncAdd(); // comptem suma (n-1 cops)
        }
        return std::sqrt(s);
    }

    // Calcula el residu relatiu: ||Ax - b|| / ||b||
    double RelativeResidual(const Matrix& A, const Vec& x, const Vec& b, OpsCounter* op)
    {
        // Calculem Ax
        Vec Ax = A.Multiply(x, op);
        if (Ax.size() != b.size()) throw std::invalid_argument("RelativeResidual: size mismatch");

        // Calculem r = Ax - b
        Vec r(Ax.size());
        for (std::size_t i = 0; i < Ax.size(); ++i) {
            r[i] = Ax[i] - b[i];
            if (op) op->IncSub(); // comptem resta
        }

        // ||r|| i ||b||
        double num = L2Norm(r, op);
        double den = L2Norm(b, op);

        // Cas especial: si ||b|| = 0, evitem divisió per zero
        if (den == 0.0) return (num == 0.0) ? 0.0 : INFINITY;
        return num / den;
    }
}
