// qubo_solvers._native.tabu_search: the tabu search (tabu.hpp) into Python-owned buffers.
#include <python.hpp>

#include <span>
#include <tabu/tabu.hpp>

namespace qs::tabu
{
namespace
{
using namespace qs::py;

Options options_from(PyObject* dict)
{
    Options o;
    static_cast<RunOptions&>(o) = run_options(dict);
    o.num_moves                 = integer_option(dict, "num_moves");
    o.settings.tenure           = integer_option(dict, "tenure");
    o.settings.tenure_random    = integer_option(dict, "tenure_random");
    o.settings.stall_limit      = integer_option(dict, "stall_limit");
    o.settings.perturb          = integer_option(dict, "perturb");
    o.settings.elite_size       = integer_option(dict, "elite_size");
    o.settings.frequency_weight = real_option(dict, "frequency_weight");
    o.settings.rank_exponent    = real_option(dict, "rank_exponent");
    return o;
}

struct Outputs
{
    std::span<const uint64_t> checkpoints;
    double*                   trace;  // checkpoints x num_runs, or null
    uint8_t*                  states;
    double*                   energies;
    uint64_t*                 moves_done;
    uint64_t*                 restarts;
    const uint8_t*            initial;
};

// The trace is written by the move callback: the core knows no checkpoints. The callback keeps no state per run (the
// threads share it): a binary search over the checkpoints per move, O(log k) against the move's O(n). Without
// checkpoints the callback is the no-op and compiles away.
template <QuboMatrix Matrix>
RunStats execute(const Matrix& matrix, const Options& options, const Outputs& out)
{
    const size_t n         = matrix.num_variables();
    const auto   on_finish = [&](size_t run, Search<Matrix>& worker) noexcept
    {
        out.energies[run]   = worker.best_energy();
        out.moves_done[run] = worker.moves();
        out.restarts[run]   = worker.restarts();
        store_bits(worker.best_state(), n, out.states + run * n);
    };
    if (!out.trace)
    {
        return search(matrix, options, NO_OP, on_finish, out.initial);
    }
    const auto on_move = [&](size_t run, uint64_t moves, Search<Matrix>& worker) noexcept
    {
        const auto next = std::lower_bound(out.checkpoints.begin(), out.checkpoints.end(), moves);
        if (next != out.checkpoints.end() && *next == moves)
        {
            out.trace[size_t(next - out.checkpoints.begin()) * options.num_runs + run] = worker.best_energy();
        }
    };
    return search(matrix, options, on_move, on_finish, out.initial);
}
}  // namespace

PyObject* python_search(PyObject*, PyObject* args)
{
    const char* layout;
    const char* precision;
    PyObject*   input;
    PyObject*   bias;
    PyObject*   options;
    PyObject*   initial;
    PyObject*   checkpoints;
    PyObject*   trace;
    PyObject*   states;
    PyObject*   energies;
    PyObject*   moves_done;
    PyObject*   restarts;
    if (!PyArg_ParseTuple(args, "sOOsOOOOOOOO", &layout, &input, &bias, &precision, &options, &initial, &checkpoints,
                          &trace, &states, &energies, &moves_done, &restarts))
    {
        return nullptr;
    }
    const Buffer  h = Buffer::make(bias);
    const Options o = options_from(options);
    const size_t  n = h.size();

    // Buffers stay acquired while the GIL is released.
    const Buffer                state_buffer      = Buffer::make(states, true);
    const Buffer                energy_buffer     = Buffer::make(energies, true);
    const Buffer                moves_buffer      = Buffer::make(moves_done, true);
    const Buffer                restart_buffer    = Buffer::make(restarts, true);
    const std::optional<Buffer> checkpoint_buffer = optional_buffer(checkpoints);
    const std::optional<Buffer> trace_buffer      = optional_buffer(trace, true);
    const std::optional<Buffer> initial_buffer    = optional_buffer(initial);
    const size_t                num_checks        = checkpoint_buffer ? checkpoint_buffer->size() : 0;
    QS_ASSERT(checkpoint_buffer.has_value() == trace_buffer.has_value(), "Checkpoints need a trace buffer");
    const Outputs out{
        {data<const uint64_t>(checkpoint_buffer, num_checks, "Invalid checkpoints"), num_checks},
        data<double>(trace_buffer, checked_product(num_checks, o.num_runs), "Invalid trace buffer"),
        data<uint8_t>(state_buffer, checked_product(o.num_runs, n), "Invalid state buffer"),
        data<double>(energy_buffer, o.num_runs, "Invalid energy buffer"),
        data<uint64_t>(moves_buffer, o.num_runs, "Invalid moves_done buffer"),
        data<uint64_t>(restart_buffer, o.num_runs, "Invalid restart buffer"),
        data<const uint8_t>(initial_buffer, checked_product(o.num_runs, n), "Invalid initial state buffer"),
    };
    for (size_t k = 0; k < num_checks; ++k)
    {
        QS_ASSERT(out.checkpoints[k] <= o.num_moves && (k == 0 || out.checkpoints[k - 1] < out.checkpoints[k]),
                  "Checkpoints must be increasing and at most num_moves");
    }
    QS_ASSERT(num_checks == 0 || std::isinf(o.time_limit), "time_limit needs no trace");
    // Skipped runs get no on_finish.
    std::fill(out.energies, out.energies + o.num_runs, std::numeric_limits<double>::quiet_NaN());
    std::fill(out.states, out.states + o.num_runs * n, uint8_t(0));
    std::fill(out.moves_done, out.moves_done + o.num_runs, uint64_t(0));
    std::fill(out.restarts, out.restarts + o.num_runs, uint64_t(0));

    double          margin = 0;
    const NativeRun result = with_precision(
        precision,
        [&]<std::floating_point Real>()
        {
            return with_matrix<Real, Layout::csr, Layout::full>(layout, input, h,
                                                                [&](const auto& matrix)
                                                                {
                                                                    margin = tolerance(matrix);
                                                                    return execute(matrix, o, out);
                                                                });
        });
    PyObject* stats = stats_dict(result, "moves_total");
    set_item(stats, "tolerance", margin);
    return stats;
}
}  // namespace qs::tabu
