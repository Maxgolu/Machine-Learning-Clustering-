#ifndef SYM_NMF_H
#define SYM_NMF_H

#include <stdlib.h>

// Error handling function
void error_and_exit();

// Memory allocation and deallocation functions
double** allocate_matrix(int n);
void free_matrix(double** matrix, int n);

void determine_dimensions(const char* filename, int* n, int* dim);

// Data loading function
double** load_data(const char* filename, int* n, int* dim);

// Symmetric similarity matrix calculation
double** sym(double** data, int n, int dim);

// Diagonal degree matrix calculation
double** ddg(double** A, int n);

// Normalized similarity matrix calculation
double** norm(double** A, double** D, int n);

// Symmetric Non-negative Matrix Factorization (symNMF) function
double** run_symnmf(double** W, double** H, int n, int k);

// Matrix printing function (formatted to four decimal places)
void print_matrix(double** matrix, int n);

#endif // SYM_NMF_H
