// qubo_solvers._native: the one extension module, a function per solver. Each solver's function is defined in its
// folder (annealer/bindings.cpp, tabu/bindings.cpp); add a solver here and to the _native target in CMakeLists.txt.
#include <python.hpp>

namespace qs::annealer
{
PyObject* python_anneal(PyObject*, PyObject* args);
}
namespace qs::tabu
{
PyObject* python_search(PyObject*, PyObject* args);
}

namespace
{
PyObject* info(PyObject*, PyObject*)
{
    return PyUnicode_FromString(qs::build_info().data());
}

PyMethodDef methods[] = {
    {"anneal", qs::annealer::python_anneal, METH_VARARGS,
     "Simulated annealing into Python-owned buffers (qubo_solvers.annealer)."},
    {"tabu_search", qs::tabu::python_search, METH_VARARGS,
     "One-flip tabu search into Python-owned buffers (qubo_solvers.tabu)."},
    {"build_info", info, METH_NOARGS, "Compile-time build information."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", "The exception-free native solvers of qubo_solvers.", -1, methods,
    nullptr, nullptr, nullptr, nullptr,
};
}  // namespace

PyMODINIT_FUNC PyInit__native()
{
    return PyModule_Create(&module);
}
