#pragma once
// The Python side shared by the solvers' bindings (qubo_solvers._native): buffers, options, the matrix builders, the
// precision and layout dispatch, the GIL release and the statistics. Include first: it includes Python.h.
//
// The builders take a symmetric Q (dense, or a CSR triple of int64 indptr and indices and float data) and the linear
// term h, and store the pair coefficients c_ij = 2 Q_ij and the biases h_i + Q_ii. Input errors the Python wrappers
// let through abort (QS_ASSERT): the wrappers validate first.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <concepts>
#include <core.hpp>
#include <cstring>
#include <matrices/csr.hpp>
#include <matrices/dense.hpp>
#include <matrices/triangle.hpp>
#include <optional>
#include <runs.hpp>
#include <vector>
#ifdef __cpp_exceptions
#error "The Python extension must compile with C++ exceptions disabled"
#endif

namespace qs::py
{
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

    Buffer(Buffer&& other) noexcept : m_view(other.m_view)
    {
        other.m_view.obj = nullptr;  // PyBuffer_Release ignores a view without an object
    }

    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer& operator=(Buffer&&)      = delete;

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

inline uint64_t integer_option(PyObject* options, const char* key)
{
    PyObject* value = PyDict_GetItemString(options, key);
    QS_ASSERT(value && PyLong_Check(value), "Invalid integer option");
    uint64_t out = PyLong_AsUnsignedLongLong(value);
    QS_ASSERT(!PyErr_Occurred(), "Integer option out of range");
    return out;
}

inline double real_option(PyObject* options, const char* key)
{
    PyObject* value = PyDict_GetItemString(options, key);
    QS_ASSERT(value, "Missing real option");
    double out = PyFloat_AsDouble(value);
    QS_ASSERT(!PyErr_Occurred(), "Invalid real option");
    return out;
}

// The options every solver takes (runs.hpp) from the option dict: num_runs, seed, run_start, threads, time_limit.
inline RunOptions run_options(PyObject* options)
{
    QS_ASSERT(PyDict_Check(options), "Expected option dictionary");
    RunOptions o;
    o.num_runs             = integer_option(options, "num_runs");
    o.seed                 = integer_option(options, "seed");
    o.run_start            = integer_option(options, "run_start");
    const uint64_t threads = integer_option(options, "threads");
    QS_ASSERT(threads <= INT_MAX, "Too many threads");
    o.threads    = int(threads);
    o.time_limit = real_option(options, "time_limit");
    return o;
}

// A buffer for an optional argument: none for None.
inline std::optional<Buffer> optional_buffer(PyObject* object, bool writable = false)
{
    if (object == Py_None)
    {
        return std::nullopt;
    }
    return Buffer::make(object, writable);
}

// The items of a C-contiguous buffer of `count` items of type T. `what` names the buffer in the assertion.
template <class T>
T* data(const Buffer& buffer, size_t count, const char* what)
{
    QS_ASSERT(buffer.size() == count && size_t(buffer.view().itemsize) == sizeof(T), what);
    return static_cast<T*>(buffer.view().buf);
}

template <class T>
T* data(const std::optional<Buffer>& buffer, size_t count, const char* what)
{
    return buffer ? data<T>(*buffer, count, what) : nullptr;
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
// The layouts a solver can take, by the name the Python wrapper passes.
enum class Layout
{
    csr,             // "csr": a CSR triple
    full,            // "full": a dense n x n array, stored dense
    triangle,        // "triangle": the strict lower pair coefficients, row by row, stored as a triangle
    dense_triangle,  // "dense": a dense n x n array, stored as a triangle
};

inline Layout layout_named(const char* name)
{
    if (std::strcmp(name, "csr") == 0)
    {
        return Layout::csr;
    }
    if (std::strcmp(name, "full") == 0)
    {
        return Layout::full;
    }
    if (std::strcmp(name, "triangle") == 0)
    {
        return Layout::triangle;
    }
    QS_ASSERT(std::strcmp(name, "dense") == 0, "Unknown matrix layout");
    return Layout::dense_triangle;
}

template <std::floating_point Real, Layout L>
auto build_matrix(PyObject* input, const Buffer& h)
{
    if constexpr (L == Layout::csr)
    {
        return csr_matrix<Real>(input, h);
    }
    else if constexpr (L == Layout::full)
    {
        return dense_matrix<Real>(input, h);
    }
    else
    {
        return triangle_matrix<Real>(input, h, L == Layout::triangle);
    }
}

// f.template operator()<Real>() for the precision named "float32" or "float64".
template <class F>
decltype(auto) with_precision(const char* precision, F&& f)
{
    if (std::strcmp(precision, "float32") == 0)
    {
        return f.template operator()<float>();
    }
    QS_ASSERT(std::strcmp(precision, "float64") == 0, "Invalid precision");
    return f.template operator()<double>();
}

// A solver's call: its run statistics and the seconds spent building the native matrix.
struct NativeRun
{
    RunStats stats;
    double   build_seconds = 0;
};

// Builds the matrix of layout `name` (with the GIL, from Python buffers), then runs f(matrix) -> RunStats without
// the GIL. Only the solver's Layouts are compiled; another name aborts.
template <std::floating_point Real, Layout... Layouts, class F>
NativeRun with_matrix(const char* name, PyObject* input, const Buffer& h, F&& f)
{
    const Layout layout = layout_named(name);
    NativeRun    result;
    bool         found = false;
    const auto   run_with = [&]<Layout L>()
    {
        if (found || layout != L)
        {
            return;
        }
        found              = true;
        const auto start   = std::chrono::steady_clock::now();
        const auto matrix  = build_matrix<Real, L>(input, h);
        result.build_seconds = elapsed(start);
        PyThreadState* saved = PyEval_SaveThread();
        result.stats         = f(matrix);
        PyEval_RestoreThread(saved);
    };
    (run_with.template operator()<Layouts>(), ...);
    QS_ASSERT(found, "Matrix layout not supported by this solver");
    return result;
}

inline void set_item(PyObject* dict, const char* key, PyObject* value)
{
    QS_ASSERT(value && PyDict_SetItemString(dict, key, value) == 0, "Cannot build the statistics");
    Py_DECREF(value);
}

inline void set_item(PyObject* dict, const char* key, double value)
{
    set_item(dict, key, PyFloat_FromDouble(value));
}

inline void set_item(PyObject* dict, const char* key, uint64_t value)
{
    set_item(dict, key, PyLong_FromUnsignedLongLong(value));
}

// The statistics every solver returns; steps_key names the summed step count (sweeps_done, moves_total, ...).
inline PyObject* stats_dict(const NativeRun& run, const char* steps_key)
{
    PyObject* dict = PyDict_New();
    QS_ASSERT(dict, "Cannot build the statistics");
    set_item(dict, "working_memory_bytes", uint64_t(run.stats.working_memory_bytes));
    set_item(dict, "build_seconds", run.build_seconds);
    set_item(dict, "wall_seconds", run.stats.wall_seconds);
    set_item(dict, "initialization_seconds", run.stats.initialization_seconds);
    set_item(dict, "workers", uint64_t(run.stats.workers));
    set_item(dict, steps_key, run.stats.steps_done);
    set_item(dict, "runs_stopped", run.stats.runs_stopped);
    set_item(dict, "runs_skipped", run.stats.runs_skipped);
    return dict;
}
}  // namespace qs::py
