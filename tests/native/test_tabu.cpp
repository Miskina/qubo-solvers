// Native checks of the tabu search (tabu.hpp) that need its internals: the incremental gains and energy against a
// from-scratch computation after random sequences of moves and restarts (spec test 2), the tabu rule on a recorded
// move log (spec test 7), and dense against CSR storage, bitwise.
#include <cmath>
#include <cstdio>
#include <matrices/csr.hpp>
#include <matrices/dense.hpp>
#include <tabu/tabu.hpp>
#include <vector>

using namespace qs;

namespace
{
int failures = 0;

void check(bool condition, const char* what, size_t a = 0, size_t b = 0)
{
    if (!condition)
    {
        std::fprintf(stderr, "FAILED: %s (%zu, %zu)\n", what, a, b);
        ++failures;
    }
}

// A random symmetric pair-coefficient matrix c (dense, zero diagonal) and biases; `integer` draws integers in
// [-5, 5], else uniform reals; `density` of the pairs are nonzero.
struct Problem
{
    size_t              n;
    std::vector<double> bias;
    std::vector<double> pairs;  // n x n, symmetric, zero diagonal
};

Problem random_problem(size_t n, double density, bool integer, uint64_t seed)
{
    pcg32_random_t rng;
    pcg32_srandom_r(&rng, seed, 7);
    auto draw = [&]() {
        return integer ? double(int(pcg32_boundedrand_r(&rng, 11)) - 5) : random_uniform(rng) * 4 - 2;
    };
    Problem p{n, std::vector<double>(n), std::vector<double>(n * n, 0.0)};
    for (size_t i = 0; i < n; ++i)
    {
        p.bias[i] = draw();
        for (size_t j = 0; j < i; ++j)
        {
            if (random_uniform(rng) < density)
            {
                p.pairs[i * n + j] = p.pairs[j * n + i] = draw();
            }
        }
    }
    return p;
}

template <class Real>
DenseMatrix<Real> dense(const Problem& p)
{
    return DenseMatrix<Real>(std::vector<Real>(p.bias.begin(), p.bias.end()),
                             std::vector<Real>(p.pairs.begin(), p.pairs.end()));
}

template <class Real>
CSRMatrix<Real> csr(const Problem& p)
{
    std::vector<Real>                     values;
    std::vector<row_offset_t>   offsets{0};
    std::vector<column_index_t> columns;
    for (size_t i = 0; i < p.n; ++i)
    {
        for (size_t j = 0; j < p.n; ++j)
        {
            if (p.pairs[i * p.n + j] != 0)
            {
                values.push_back(Real(p.pairs[i * p.n + j]));
                columns.push_back(column_index_t(j));
            }
        }
        offsets.push_back(row_offset_t(values.size()));
    }
    return CSRMatrix<Real>(std::vector<Real>(p.bias.begin(), p.bias.end()), std::move(values), std::move(offsets),
                           std::move(columns));
}

// E(x) and the gains of x from the definition, in long double.
template <class Matrix>
void reference(const Problem& p, const ByteState& x, long double& energy, std::vector<long double>& gains)
{
    energy = 0;
    gains.assign(p.n, 0);
    for (size_t i = 0; i < p.n; ++i)
    {
        long double field = p.bias[i];
        for (size_t j = 0; j < p.n; ++j)
        {
            field += x.get(j) ? p.pairs[i * p.n + j] : 0.0;
        }
        gains[i] = (x.get(i) ? -1 : 1) * field;
        if (x.get(i))
        {
            energy += p.bias[i];
            for (size_t j = 0; j < i; ++j)
            {
                energy += x.get(j) ? p.pairs[i * p.n + j] : 0.0;
            }
        }
    }
}

void test_gains(bool integer)
{
    for (uint64_t seed = 0; seed < 6; ++seed)
    {
        const Problem p      = random_problem(40, 0.3, integer, seed);
        const auto    matrix = dense<double>(p);
        // A short stall limit: many restarts among the moves.
        tabu::Search<DenseMatrix<double>> search(matrix, {3, 15, 4},
                                                 tabu::relative_tolerance<double> * tabu::improvement_scale(matrix));
        search.initialize(11, seed, nullptr);
        uint64_t restarts = 0;
        for (size_t step = 0; step < 3000; ++step)
        {
            restarts += search.step().restarted;
            long double              energy;
            std::vector<long double> gains;
            reference<DenseMatrix<double>>(p, search.state(), energy, gains);
            const long double scale = integer ? 0 : 1e-9 * (1 + std::fabs(energy));
            check(std::fabs(search.energy() - energy) <= scale, "energy against the definition", seed, step);
            for (size_t i = 0; i < p.n; ++i)
            {
                check(std::fabs(search.gains()[i] - gains[i]) <= (integer ? 0 : 1e-9 * (1 + std::fabs(gains[i]))),
                      "gain against the definition", seed, i);
            }
        }
        check(restarts > 10 && restarts == search.restarts(), "restarts happened", seed, restarts);
    }
}

void test_tabu_rule()
{
    for (size_t tenure : {0, 1, 5, 12})
    {
        const Problem p      = random_problem(30, 0.5, true, 100 + tenure);
        const auto    matrix = dense<double>(p);
        tabu::Search<DenseMatrix<double>> search(matrix, {tenure, 40, 3},
                                                 tabu::relative_tolerance<double> * tabu::improvement_scale(matrix));
        search.initialize(5, tenure, nullptr);
        std::vector<int64_t> last(p.n, -1);  // move index of the last flip since the last restart
        size_t               aspirations = 0;
        for (int64_t t = 0; t < 5000; ++t)
        {
            const double incumbent = search.best_energy();  // integer coefficients: exact
            const auto   move      = search.step();
            const size_t i         = move.variable;
            // flipped at move t0, the variable is tabu for moves t0 + 1, ..., t0 + tenure
            const bool tabu = last[i] >= 0 && t <= last[i] + int64_t(tenure);
            check(tabu == move.aspiration, "aspiration flag is the tabu status", size_t(t), i);
            if (tabu)
            {
                ++aspirations;
                check(search.energy() < incumbent && move.improved, "a tabu variable flips only to beat the incumbent",
                      size_t(t), i);
            }
            last[i] = t;
            if (move.restarted)
            {
                std::fill(last.begin(), last.end(), -1);
            }
        }
        if (tenure == 0)
        {
            check(aspirations == 0, "tenure 0 has no tabu variables", aspirations);
        }
    }
}

void test_dense_csr_bitwise()
{
    for (bool integer : {true, false})
    {
        const Problem p = random_problem(50, 0.2, integer, 77);
        const auto    a = dense<double>(p);
        const auto    b = csr<double>(p);
        const double  tolerance = tabu::relative_tolerance<double> * tabu::improvement_scale(a);
        check(tolerance == tabu::relative_tolerance<double> * tabu::improvement_scale(b), "same tolerance");
        tabu::Search<DenseMatrix<double>> x(a, {6, 80, 5}, tolerance);
        tabu::Search<CSRMatrix<double>>   y(b, {6, 80, 5}, tolerance);
        x.initialize(3, 9, nullptr);
        y.initialize(3, 9, nullptr);
        for (size_t step = 0; step < 4000; ++step)
        {
            const auto u = x.step();
            const auto v = y.step();
            check(u.variable == v.variable && u.restarted == v.restarted, "same move", step);
            check(x.energy() == y.energy(), "bitwise energy", step);
        }
        for (size_t i = 0; i < p.n; ++i)
        {
            check(x.gains()[i] == y.gains()[i] && x.best_state().get(i) == y.best_state().get(i), "bitwise state", i);
        }
        check(x.best_energy() == y.best_energy(), "bitwise incumbent");
    }
}
}  // namespace

int main()
{
    test_gains(true);
    test_gains(false);
    test_tabu_rule();
    test_dense_csr_bitwise();
    if (failures)
    {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::puts("tabu native tests passed");
    return 0;
}
