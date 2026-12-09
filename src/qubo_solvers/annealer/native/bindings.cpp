#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <concepts>
#include <cstring>
#include <energy.hpp>
#include <matrices/csr.hpp>
#include <matrices/dense.hpp>
#include <matrices/triangle.hpp>
#include <memory>
#include <solver.hpp>
#ifdef __cpp_exceptions
#error "The Python extension must compile with C++ exceptions disabled"
#endif
using namespace annealer;

class Buffer
{
   public:
    static Buffer make(PyObject* object, bool writable = false)
    {
        Py_buffer view{};
        const int status =
            PyObject_GetBuffer(object, &view,
                               PyBUF_FORMAT | PyBUF_ND | PyBUF_C_CONTIGUOUS |
                                   (writable ? PyBUF_WRITABLE : 0));
        QS_ASSERT(status == 0, "Cannot acquire Python buffer");
        return Buffer(view);
    }

    ~Buffer()
    {
        PyBuffer_Release(&m_view);
    }

    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;

    const Py_buffer& view() const noexcept
    {
        return m_view;
    }

    double value(size_t i) const
    {
        if (m_view.itemsize == 4 && std::strcmp(m_view.format, "f") == 0)
        {
            return static_cast<const float*>(m_view.buf)[i];
        }
        QS_ASSERT(
            m_view.itemsize == 8 && std::strcmp(m_view.format, "d") == 0,
            "Expected float32/float64 buffer");
        return static_cast<const double*>(m_view.buf)[i];
    }

    size_t size() const noexcept
    {
        return size_t(m_view.len / m_view.itemsize);
    }

    void check(int dimensions) const
    {
        QS_ASSERT(m_view.ndim == dimensions, "Invalid buffer dimensions");
        for (size_t i = 0; i < size(); ++i)
        {
            QS_ASSERT(std::isfinite(value(i)),
                            "Nonfinite input coefficient");
        }
    }

   private:
    explicit Buffer(Py_buffer view) noexcept : m_view(view)
    {
    }

    Py_buffer m_view;
};

uint64_t integer_option(PyObject* options, const char* key)
{
    PyObject* value = PyDict_GetItemString(options, key);
    QS_ASSERT(value && PyLong_Check(value), "Invalid integer option");
    uint64_t out = PyLong_AsUnsignedLongLong(value);
    QS_ASSERT(!PyErr_Occurred(), "Integer option out of range");
    return out;
}

double real_option(PyObject* options, const char* key)
{
    PyObject* value = PyDict_GetItemString(options, key);
    QS_ASSERT(value, "Missing real option");
    double out = PyFloat_AsDouble(value);
    QS_ASSERT(!PyErr_Occurred(), "Invalid real option");
    return out;
}

Options options_from(PyObject* options)
{
    QS_ASSERT(PyDict_Check(options), "Expected option dictionary");
    Options o;
    o.num_runs       = integer_option(options, "num_runs");
    o.num_sweeps     = integer_option(options, "num_sweeps");
    o.seed           = integer_option(options, "seed");
    o.run_start      = integer_option(options, "run_start");
    uint64_t threads = integer_option(options, "threads");
    QS_ASSERT(threads <= INT_MAX, "Too many threads");
    o.threads = int(threads);
    o.t_start = real_option(options, "t_start");
    o.t_end   = real_option(options, "t_end");
    o.time_limit = real_option(options, "time_limit");
    return o;
}

std::vector<uint8_t> initial_bits(PyObject* initial, Options o, size_t n)
{
    if (initial == Py_None)
    {
        return {};
    }
    Buffer a = Buffer::make(initial);
    QS_ASSERT(a.view().ndim == 2 && a.view().itemsize == 1,
                    "Invalid initial state buffer");
    QS_ASSERT(size_t(a.view().shape[0]) == o.num_runs &&
                        size_t(a.view().shape[1]) == n,
                    "Wrong initial state shape");
    auto* p = static_cast<const uint8_t*>(a.view().buf);
    return {p, p + a.size()};
}

template <std::floating_point R>
CSRMatrix<R> csr_matrix(PyObject* input, const Buffer& h)
{
    h.check(1);
    const size_t n = h.size();
    QS_ASSERT(PyTuple_Check(input) && PyTuple_Size(input) == 3,
                    "Expected CSR triple");
    Buffer ptr  = Buffer::make(PyTuple_GetItem(input, 0));
    Buffer col  = Buffer::make(PyTuple_GetItem(input, 1));
    Buffer data = Buffer::make(PyTuple_GetItem(input, 2));
    data.check(1);
    QS_ASSERT(ptr.view().ndim == 1 && col.view().ndim == 1 &&
                        ptr.view().itemsize == 8 && col.view().itemsize == 8,
                    "Expected int64 CSR indices");
    QS_ASSERT(ptr.size() == n + 1 && col.size() == data.size(),
                    "Invalid CSR sizes");
    QS_ASSERT(data.size() <= size_t(UINT32_MAX),
                    "CSR has more than UINT32_MAX stored entries");
    const auto* p = static_cast<const int64_t*>(ptr.view().buf);
    const auto* j = static_cast<const int64_t*>(col.view().buf);
    QS_ASSERT(p[0] == 0 && p[n] == int64_t(data.size()),
                    "Invalid CSR endpoints");
    for (size_t i = 0; i < n; ++i)
    {
        QS_ASSERT(
            p[i] >= 0 && p[i] <= p[i + 1] && uint64_t(p[i + 1]) <= data.size(),
            "Invalid CSR offsets");
        int64_t last = -1;
        for (int64_t k = p[i]; k < p[i + 1]; ++k)
        {
            QS_ASSERT(j[k] > last && j[k] >= 0 && uint64_t(j[k]) < n,
                            "Invalid CSR columns");
            last = j[k];
        }
    }
    std::vector<R>              biases(n);
    std::vector<R>              values;
    std::vector<row_offset_t>   offsets{0};
    std::vector<column_index_t> columns;
    for (size_t i = 0; i < n; ++i)
    {
        double bias = h.value(i);
        for (int64_t k = p[i]; k < p[i + 1]; ++k)
        {
            size_t column = size_t(j[k]);
            double v      = data.value(k);
            if (column == i)
            {
                bias += v;
                continue;
            }
            auto begin = j + p[column];
            auto end   = j + p[column + 1];
            auto found = std::lower_bound(begin, end, int64_t(i));
            QS_ASSERT(v == 0 || (found != end && *found == int64_t(i) &&
                                       data.value(found - j) == v),
                            "CSR Q must be symmetric");
            if (v != 0)
            {
                columns.push_back(column_index_t(column));
                values.push_back(R(2 * v));
            }
        }
        biases[i] = R(bias);
        offsets.push_back(row_offset_t(values.size()));
    }
    return CSRMatrix<R>(std::move(biases), std::move(values),
                        std::move(offsets), std::move(columns));
}

template <std::floating_point R>
TriangleMatrix<R> triangle_matrix(PyObject* input, const Buffer& h,
                                  bool already_packed)
{
    h.check(1);
    const size_t n            = h.size();
    Buffer       coefficients = Buffer::make(input);
    coefficients.check(already_packed ? 1 : 2);
    std::vector<R> biases(n);
    std::vector<R> values(triangle_size(n));
    if (already_packed)
    {
        QS_ASSERT(coefficients.size() == values.size(),
                        "Invalid triangle size");
        for (size_t i = 0; i < n; ++i)
        {
            biases[i] = R(h.value(i));
        }
        for (size_t i = 0; i < values.size(); ++i)
        {
            values[i] = R(coefficients.value(i));
        }
    }
    else
    {
        QS_ASSERT(size_t(coefficients.view().shape[0]) == n &&
                            size_t(coefficients.view().shape[1]) == n,
                        "Invalid dense shape");
        for (size_t i = 0; i < n; ++i)
        {
            biases[i] = R(h.value(i) + coefficients.value(i * n + i));
            for (size_t j = 0; j < i; ++j)
            {
                const double v = coefficients.value(i * n + j);
                QS_ASSERT(v == coefficients.value(j * n + i),
                                "Dense Q must be symmetric");
                values[i * (i - 1) / 2 + j] = R(2 * v);
            }
        }
    }
    return TriangleMatrix<R>(std::move(biases), std::move(values));
}

template <std::floating_point R>
DenseMatrix<R> dense_matrix(PyObject* input, const Buffer& h)
{
    h.check(1);
    const size_t n            = h.size();
    Buffer       coefficients = Buffer::make(input);
    coefficients.check(2);
    QS_ASSERT(size_t(coefficients.view().shape[0]) == n &&
                        size_t(coefficients.view().shape[1]) == n,
                    "Invalid dense shape");
    std::vector<R> biases(n);
    std::vector<R> values(checked_product(n, n), R(0));
    for (size_t i = 0; i < n; ++i)
    {
        biases[i] = R(h.value(i) + coefficients.value(i * n + i));
        for (size_t j = 0; j < i; ++j)
        {
            const double v = coefficients.value(i * n + j);
            QS_ASSERT(v == coefficients.value(j * n + i),
                            "Dense Q must be symmetric");
            values[i * n + j] = values[j * n + i] = R(2 * v);
        }
    }
    return DenseMatrix<R>(std::move(biases), std::move(values));
}

// The front-end chooses a concrete kernel once. No representation switches
// occur inside proposals, neighbor updates, or state accesses.
// Snapshots: snap_slot[step] (step 0..num_sweeps) is the slot a step's states go to, or -1; snaps is
// [slots, num_runs, num_variables] bytes. Both null when no snapshot was requested.
template <annealer::State StateType, QuboMatrix Matrix>
RunStats execute(Matrix matrix, Options options, double* trace, uint8_t* states,
                 double* final, const uint8_t* initial, const int64_t* snap_slot,
                 uint8_t* snaps)
{
    const size_t num_variables = matrix.num_variables();
    const auto   on_finish =
        [=, &matrix](size_t run, const StateType& state) noexcept
    {
        final[run] = trace ? trace[options.num_sweeps * options.num_runs + run]
                           : compute_energy(matrix, state);
        for (size_t i = 0; i < num_variables; ++i)
        {
            states[run * num_variables + i] = state.get(i);
        }
    };
    RunStats stats;
    Py_BEGIN_ALLOW_THREADS if (trace || snaps)
    {
        const auto on_sample = [=, &matrix](size_t run, size_t step,
                                            const StateType& state) noexcept
        {
            if (trace)
            {
                trace[step * options.num_runs + run] =
                    compute_energy(matrix, state);
            }
            if (snaps && snap_slot[step] >= 0)
            {
                uint8_t* out =
                    snaps + (size_t(snap_slot[step]) * options.num_runs + run) *
                                num_variables;
                for (size_t i = 0; i < num_variables; ++i)
                {
                    out[i] = state.get(i);
                }
            }
        };
        stats = annealer::anneal<Matrix, StateType>(matrix, options, on_sample,
                                                    on_finish, initial);
    }
    else
    {
        stats = annealer::anneal<Matrix, StateType>(matrix, options, NO_OP,
                                                    on_finish, initial);
    }
    Py_END_ALLOW_THREADS return stats;
}

template <std::floating_point Real, annealer::State StateType>
RunStats select_matrix(const char* kind, PyObject* input, const Buffer& h,
                       Options options, double* trace, uint8_t* states,
                       double* final, const uint8_t* initial,
                       const int64_t* snap_slot, uint8_t* snaps)
{
    if (std::strcmp(kind, "csr") == 0)
    {
        return execute<StateType>(csr_matrix<Real>(input, h), options, trace,
                                  states, final, initial, snap_slot, snaps);
    }
    if (std::strcmp(kind, "dense_full") == 0)
    {
        return execute<StateType>(dense_matrix<Real>(input, h), options, trace,
                                  states, final, initial, snap_slot, snaps);
    }
    if (std::strcmp(kind, "triangle") == 0)
    {
        return execute<StateType>(triangle_matrix<Real>(input, h, true),
                                  options, trace, states, final, initial,
                                  snap_slot, snaps);
    }
    QS_ASSERT(std::strcmp(kind, "dense") == 0, "Unknown matrix kind");
    return execute<StateType>(triangle_matrix<Real>(input, h, false), options,
                              trace, states, final, initial, snap_slot, snaps);
}

template <std::floating_point Real>
RunStats select_state(bool packed, const char* kind, PyObject* input,
                      const Buffer& h, Options options, double* trace,
                      uint8_t* states, double* final, const uint8_t* initial,
                      const int64_t* snap_slot, uint8_t* snaps)
{
    if (packed)
    {
        return select_matrix<Real, PackedState>(kind, input, h, options, trace,
                                                states, final, initial,
                                                snap_slot, snaps);
    }
    return select_matrix<Real, ByteState>(kind, input, h, options, trace,
                                          states, final, initial, snap_slot,
                                          snaps);
}

PyObject* run(PyObject*, PyObject* args)
{
    const char* kind;
    const char* precision;
    PyObject*   input;
    PyObject*   bias;
    PyObject*   options;
    PyObject*   initial;
    PyObject*   trace;
    PyObject*   states;
    PyObject*   final;
    PyObject*   snap_slots = Py_None;
    PyObject*   snapshots  = Py_None;
    if (!PyArg_ParseTuple(args, "sOOsOOOOO|OO", &kind, &input, &bias, &precision,
                          &options, &initial, &trace, &states, &final,
                          &snap_slots, &snapshots))
    {
        return nullptr;
    }
    QS_ASSERT(std::strcmp(precision, "float32") == 0 ||
                        std::strcmp(precision, "float64") == 0,
                    "Invalid precision");
    Buffer  h            = Buffer::make(bias);
    Options o            = options_from(options);
    auto    init         = initial_bits(initial, o, h.size());
    Buffer  final_buffer = Buffer::make(final, true);
    QS_ASSERT(
        final_buffer.size() == o.num_runs && final_buffer.view().itemsize == 8,
        "Invalid final-energy buffer");
    double*  final_data = static_cast<double*>(final_buffer.view().buf);
    QS_ASSERT(trace == Py_None || std::isinf(o.time_limit),
                    "time_limit needs no trace");
    std::fill(final_data, final_data + o.num_runs,
              std::numeric_limits<double>::quiet_NaN());
    double*  trace_data = nullptr;
    uint8_t* state_data = nullptr;
    // Buffers must remain acquired while the GIL is released.
    Buffer trace_buffer =
        Buffer::make(trace == Py_None ? final : trace, trace != Py_None);
    Buffer state_buffer = Buffer::make(states, true);
    if (trace != Py_None)
    {
        QS_ASSERT(trace_buffer.size() ==
                                checked_product(o.num_sweeps + 1, o.num_runs) &&
                            trace_buffer.view().itemsize == 8,
                        "Invalid trace shape");
        trace_data = static_cast<double*>(trace_buffer.view().buf);
    }
    QS_ASSERT(
        state_buffer.view().ndim == 2 &&
            size_t(state_buffer.view().shape[0]) == o.num_runs &&
            size_t(state_buffer.view().shape[1]) == h.size() &&
            state_buffer.size() == checked_product(o.num_runs, h.size()) &&
            state_buffer.view().itemsize == 1,
        "Invalid state shape");
    state_data       = static_cast<uint8_t*>(state_buffer.view().buf);
    // Snapshots of the states at chosen sweeps (both buffers or neither).
    QS_ASSERT((snap_slots == Py_None) == (snapshots == Py_None),
                    "Snapshots need both the slot table and the buffer");
    QS_ASSERT(snapshots == Py_None || std::isinf(o.time_limit),
                    "time_limit needs no snapshots");
    Buffer slot_buffer =
        Buffer::make(snap_slots == Py_None ? final : snap_slots);
    Buffer snap_buffer =
        Buffer::make(snapshots == Py_None ? final : snapshots,
                     snapshots != Py_None);
    const int64_t* slot_data = nullptr;
    uint8_t*       snap_data = nullptr;
    if (snapshots != Py_None)
    {
        QS_ASSERT(slot_buffer.size() == o.num_sweeps + 1 &&
                            slot_buffer.view().itemsize == 8,
                        "Invalid snapshot slot table");
        slot_data = static_cast<const int64_t*>(slot_buffer.view().buf);
        int64_t slots = 0;
        for (size_t t = 0; t <= o.num_sweeps; ++t)
        {
            slots = std::max<int64_t>(slots, slot_data[t] + 1);
        }
        QS_ASSERT(snap_buffer.view().ndim == 3 &&
                            snap_buffer.view().shape[0] == slots &&
                            size_t(snap_buffer.view().shape[1]) == o.num_runs &&
                            size_t(snap_buffer.view().shape[2]) == h.size() &&
                            snap_buffer.view().itemsize == 1,
                        "Invalid snapshot shape");
        snap_data = static_cast<uint8_t*>(snap_buffer.view().buf);
    }
    PyObject* packed = PyDict_GetItemString(options, "packed");
    QS_ASSERT(packed && PyBool_Check(packed), "Invalid state kind");
    const uint8_t* initial_data = init.empty() ? nullptr : init.data();
    const bool     use_packed   = packed == Py_True;
    const RunStats stats =
        std::strcmp(precision, "float32") == 0
            ? select_state<float>(use_packed, kind, input, h, o, trace_data,
                                  state_data, final_data, initial_data,
                                  slot_data, snap_data)
            : select_state<double>(use_packed, kind, input, h, o, trace_data,
                                   state_data, final_data, initial_data,
                                   slot_data, snap_data);
    return Py_BuildValue(
        "{s:K,s:d,s:d,s:i,s:K,s:K,s:K}", "working_memory_bytes",
        static_cast<unsigned long long>(stats.working_memory_bytes),
        "wall_seconds", stats.wall_seconds, "initialization_seconds",
        stats.initialization_seconds, "workers", stats.workers, "sweeps_done",
        static_cast<unsigned long long>(stats.sweeps_done), "runs_stopped",
        static_cast<unsigned long long>(stats.runs_stopped), "runs_skipped",
        static_cast<unsigned long long>(stats.runs_skipped));
}

PyObject* info(PyObject*, PyObject*)
{
    return PyUnicode_FromString(build_info().data());
}

PyMethodDef methods[] = {
    {       "run",     run, METH_VARARGS,
     "Run the selected kernel into Python-owned buffers."                  },
    {"build_info",    info,  METH_NOARGS, "Compile-time build information."},
    {     nullptr, nullptr,            0,                           nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_core",
                      "Exception-free CPU simulated annealing.", -1, methods};

PyMODINIT_FUNC PyInit__core()
{
    return PyModule_Create(&module);
}
