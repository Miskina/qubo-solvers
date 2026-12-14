// qubo_solvers._native.anneal: the annealer (solver.hpp) into Python-owned buffers.
#include <python.hpp>

#include <annealer/solver.hpp>
#include <energy.hpp>

namespace qs::annealer
{
namespace
{
using namespace qs::py;

Options options_from(PyObject* dict)
{
    Options o;
    static_cast<RunOptions&>(o) = run_options(dict);
    o.num_sweeps                = integer_option(dict, "num_sweeps");
    o.t_start                   = real_option(dict, "t_start");
    o.t_end                     = real_option(dict, "t_end");
    return o;
}

struct Outputs
{
    double*        trace;  // (num_sweeps + 1) x num_runs, or null
    uint8_t*       states;
    double*        final;
    const uint8_t* initial;
    // Snapshots: snap_slot[step] (step 0..num_sweeps) is the slot a step's states go to, or -1; snaps is
    // slots x num_runs x n bytes. Both null when no snapshot was requested.
    const int64_t* snap_slot;
    uint8_t*       snaps;
};

// The state representation is chosen once: no representation switches inside proposals, neighbour updates or state
// accesses. Final energies are the trace's last row, or computed once per run without a trace.
template <State StateType, QuboMatrix Matrix>
RunStats execute(const Matrix& matrix, const Options& options, const Outputs& out)
{
    const size_t n         = matrix.num_variables();
    const auto   on_finish = [&](size_t run, const StateType& state) noexcept
    {
        out.final[run] = out.trace ? out.trace[options.num_sweeps * options.num_runs + run]
                                   : compute_energy(matrix, state);
        store_bits(state, n, out.states + run * n);
    };
    if (!out.trace && !out.snaps)
    {
        return anneal<Matrix, StateType>(matrix, options, NO_OP, on_finish, out.initial);
    }
    const auto on_sample = [&](size_t run, size_t step, const StateType& state) noexcept
    {
        if (out.trace)
        {
            out.trace[step * options.num_runs + run] = compute_energy(matrix, state);
        }
        if (out.snaps && out.snap_slot[step] >= 0)
        {
            store_bits(state, n, out.snaps + (size_t(out.snap_slot[step]) * options.num_runs + run) * n);
        }
    };
    return anneal<Matrix, StateType>(matrix, options, on_sample, on_finish, out.initial);
}
}  // namespace

PyObject* python_anneal(PyObject*, PyObject* args)
{
    const char* layout;
    const char* precision;
    PyObject*   input;
    PyObject*   bias;
    PyObject*   options;
    PyObject*   initial;
    PyObject*   trace;
    PyObject*   states;
    PyObject*   final;
    PyObject*   snap_slots;
    PyObject*   snapshots;
    if (!PyArg_ParseTuple(args, "sOOsOOOOOOO", &layout, &input, &bias, &precision, &options, &initial, &trace, &states,
                          &final, &snap_slots, &snapshots))
    {
        return nullptr;
    }
    const Buffer  h = Buffer::make(bias);
    const Options o = options_from(options);
    const size_t  n = h.size();
    PyObject* packed = PyDict_GetItemString(options, "packed");
    QS_ASSERT(packed && PyBool_Check(packed), "Invalid state kind");
    QS_ASSERT(trace == Py_None || std::isinf(o.time_limit), "time_limit needs no trace");
    QS_ASSERT((snap_slots == Py_None) == (snapshots == Py_None), "Snapshots need both the slot table and the buffer");
    QS_ASSERT(snapshots == Py_None || std::isinf(o.time_limit), "time_limit needs no snapshots");

    // Buffers stay acquired while the GIL is released.
    const Buffer                state_buffer   = Buffer::make(states, true);
    const Buffer                final_buffer   = Buffer::make(final, true);
    const std::optional<Buffer> trace_buffer   = optional_buffer(trace, true);
    const std::optional<Buffer> initial_buffer = optional_buffer(initial);
    const std::optional<Buffer> slot_buffer    = optional_buffer(snap_slots);
    const std::optional<Buffer> snap_buffer    = optional_buffer(snapshots, true);
    const int64_t* snap_slot = data<const int64_t>(slot_buffer, o.num_sweeps + 1, "Invalid snapshot slot table");
    int64_t        slots     = 0;
    for (size_t t = 0; snap_slot && t <= o.num_sweeps; ++t)
    {
        slots = std::max<int64_t>(slots, snap_slot[t] + 1);
    }
    const Outputs out{
        data<double>(trace_buffer, checked_product(o.num_sweeps + 1, o.num_runs), "Invalid trace shape"),
        data<uint8_t>(state_buffer, checked_product(o.num_runs, n), "Invalid state shape"),
        data<double>(final_buffer, o.num_runs, "Invalid final-energy buffer"),
        data<const uint8_t>(initial_buffer, checked_product(o.num_runs, n), "Wrong initial state shape"),
        snap_slot,
        data<uint8_t>(snap_buffer, checked_product(size_t(slots), checked_product(o.num_runs, n)),
                      "Invalid snapshot shape"),
    };
    std::fill(out.final, out.final + o.num_runs, std::numeric_limits<double>::quiet_NaN());

    const NativeRun result = with_precision(
        precision,
        [&]<std::floating_point Real>()
        {
            return with_matrix<Real, Layout::csr, Layout::full, Layout::triangle, Layout::dense_triangle>(
                layout, input, h,
                [&](const auto& matrix)
                {
                    return packed == Py_True ? execute<PackedState>(matrix, o, out)
                                             : execute<ByteState>(matrix, o, out);
                });
        });
    return stats_dict(result, "sweeps_done");
}
}  // namespace qs::annealer
