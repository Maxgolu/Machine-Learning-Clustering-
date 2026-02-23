#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "symnmf.h"
#include <stdio.h>

// Helper function to convert Python list of lists (2D list) to C matrix (double**)
double** pylist_to_cmatrix(PyObject* py_list, int rows, int cols) {
    double** matrix = allocate_matrix(rows);
    if (matrix == NULL) {
        PyErr_SetString(PyExc_MemoryError, "Memory allocation failed");
        return NULL;
    }

    for (int i = 0; i < rows; i++) {
        PyObject* row = PyList_GetItem(py_list, i);
        if (!PyList_Check(row)) {
            PyErr_SetString(PyExc_TypeError, "Expected a list of lists");
            free_matrix(matrix, rows);
            return NULL;
        }
        for (int j = 0; j < cols; j++) {
            PyObject* item = PyList_GetItem(row, j);
            matrix[i][j] = PyFloat_AsDouble(item);
        }
    }
    return matrix;
}

// Helper function to convert C matrix (double**) to Python list of lists
PyObject* cmatrix_to_pylist(double** matrix, int rows, int cols) {
    PyObject* py_list = PyList_New(rows);
    for (int i = 0; i < rows; i++) {
        PyObject* row = PyList_New(cols);
        for (int j = 0; j < cols; j++) {
            PyList_SetItem(row, j, PyFloat_FromDouble(matrix[i][j]));
        }
        PyList_SetItem(py_list, i, row);
    }
    return py_list;
}

// Wrapper for sym function
static PyObject* py_sym(PyObject* self, PyObject* args) {
    PyObject* py_X;
    if (!PyArg_ParseTuple(args, "O", &py_X)) {
        return NULL;
    }

    int n = PyList_Size(py_X);
    int dim = PyList_Size(PyList_GetItem(py_X, 0));

    double** X = pylist_to_cmatrix(py_X, n, dim);
    if (X == NULL) return NULL;

    double** A = sym(X, n, dim);
    free_matrix(X, n);
    if (A == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to calculate similarity matrix");
        return NULL;
    }

    PyObject* result = cmatrix_to_pylist(A, n, n);
    free_matrix(A, n);
    return result;
}

// Wrapper for ddg function
static PyObject* py_ddg(PyObject* self, PyObject* args) {
    PyObject* py_X;
    if (!PyArg_ParseTuple(args, "O", &py_X)) {
        return NULL;
    }

    int n = PyList_Size(py_X);
    int dim = PyList_Size(PyList_GetItem(py_X, 0));

    double** X = pylist_to_cmatrix(py_X, n, dim);
    if (X == NULL) return NULL;

    double** A = sym(X, n, dim);
    free_matrix(X, n);
    if (A == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to calculate similarity matrix");
        return NULL;
    }

    double** D = ddg(A, n);
    free_matrix(A, n);
    if (D == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to calculate diagonal degree matrix");
        return NULL;
    }

    PyObject* result = cmatrix_to_pylist(D, n, n);
    free_matrix(D, n);
    return result;
}

// Wrapper for norm function
static PyObject* py_norm(PyObject* self, PyObject* args) {
    PyObject* py_X;
    if (!PyArg_ParseTuple(args, "O", &py_X)) {
        return NULL;
    }

    int n = PyList_Size(py_X);
    int dim = PyList_Size(PyList_GetItem(py_X, 0));

    double** X = pylist_to_cmatrix(py_X, n, dim);
    if (X == NULL) return NULL;

    double** A = sym(X, n, dim);
    if (A == NULL) {
        free_matrix(X, n);
        PyErr_SetString(PyExc_RuntimeError, "Failed to calculate similarity matrix");
        return NULL;
    }

    double** D = ddg(A, n);
    if (D == NULL) {
        free_matrix(X, n);
        free_matrix(A, n);
        PyErr_SetString(PyExc_RuntimeError, "Failed to calculate diagonal degree matrix");
        return NULL;
    }

    double** W = norm(A, D, n);
    free_matrix(X, n);
    free_matrix(A, n);
    free_matrix(D, n);
    if (W == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to calculate normalized similarity matrix");
        return NULL;
    }

    PyObject* result = cmatrix_to_pylist(W, n, n);
    free_matrix(W, n);
    return result;}


// Wrapper for run_symnmf function
static PyObject* py_run_symnmf(PyObject* self, PyObject* args) {
    PyObject* py_W = NULL;
    PyObject* py_H_init = NULL;
    int n = -1;
    int k = -1;
    if (!PyArg_ParseTuple(args, "OOii", &py_W, &py_H_init, &n, &k)) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to parse arguments in py_run_symnmf");
        return NULL;
    }

    double** W = pylist_to_cmatrix(py_W, n, n);
    if (W == NULL) return NULL;

    double** H_init = pylist_to_cmatrix(py_H_init, n, k);
    if (H_init == NULL) {
        free_matrix(W, n);
        return NULL;
    }

    double** H_final = run_symnmf(W, H_init, n, k);
    if (H_final == NULL) {
        free_matrix(W, n);
        free_matrix(H_init, n);
        PyErr_SetString(PyExc_RuntimeError, "Failed to run symnmf algorithm");
        return NULL;
    }

    PyObject* result = cmatrix_to_pylist(H_final, n, k);
    free_matrix(W, n);
    free_matrix(H_init, n);
    free_matrix(H_final, n);
    return result;
}

// Method definitions for Python module
static PyMethodDef SymnmfMethods[] = {
    {"sym", py_sym, METH_VARARGS, "Calculate similarity matrix A"},
    {"ddg", py_ddg, METH_VARARGS, "Calculate diagonal degree matrix D"},
    {"norm", py_norm, METH_VARARGS, "Calculate normalized similarity matrix W"},
    {"run_symnmf", py_run_symnmf, METH_VARARGS, "Run symNMF algorithm to find matrix H"},
    {NULL, NULL, 0, NULL}
};

// Module definition
static struct PyModuleDef symnmfmodule = {
    PyModuleDef_HEAD_INIT,
    "symnmf",
    NULL,
    -1,
    SymnmfMethods
};

// Module initialization
PyMODINIT_FUNC PyInit_symnmf(void) {
    return PyModule_Create(&symnmfmodule);
}
