#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define EPSILON 0.0001
#define MAX_ITER 300

/* Error handling function */
void error_and_exit() {
    printf("An Error Has Occurred\n");
    exit(1);
}

void determine_dimensions(const char* filename, int* n, int* dim) {
    FILE* file;
    char line[1024];
    char* token;
    *n = 0;
    *dim = 0;

    /* Open the file for reading */
    file = fopen(filename, "r");
    if (file == NULL) {
        error_and_exit();
    }

    /* Read the first line to determine the number of dimensions */
    if (fgets(line, sizeof(line), file) != NULL) {
        (*n)++; /* Include the first line in the count */
        token = strtok(line, ",");
        while (token != NULL) {
            (*dim)++;
            token = strtok(NULL, ",");
        }
    }

    /* Count the remaining lines */
    while (fgets(line, sizeof(line), file) != NULL) {
        (*n)++;
    }

    /* Check if the file is empty (n or dim are still zero) */
    if (*n == 0 || *dim == 0) {
        printf("An Error Has Occurred - The file is empty.\n");
        fclose(file);
        exit(1);
    }
    fclose(file);
}




/* Allocate memory for an n x n matrix */
double** allocate_matrix(int n) {
    double** matrix;
    int i;
    
    matrix = (double**)malloc(n * sizeof(double*));
    if (matrix == NULL) error_and_exit();
    for (i = 0; i < n; i++) {
        matrix[i] = (double*)malloc(n * sizeof(double));
        if (matrix[i] == NULL) error_and_exit();
    }

    return matrix;
}

/* Free allocated matrix memory */
void free_matrix(double** matrix, int n) {
    int i;
    if (matrix == NULL) {
        printf("Attempted to free a NULL matrix pointer\n");
        return;
    }
    /* Free each row, ensuring each pointer is valid before freeing */
    for (i = 0; i < n; i++) {
        if (matrix[i] != NULL) {
            free(matrix[i]);
            matrix[i] = NULL; /* Set each row to NULL to avoid double-free issues */
        }
    }

    /* Free the matrix pointer itself */
    free(matrix);
    matrix = NULL;  /* Set matrix pointer to NULL after freeing */
}

void handle_allocation_error(double** matrix, double** free1, double** free2, double** free3, int n) {
    if (matrix == NULL) {
        if (free1 != NULL) free_matrix(free1, n);
        if (free2 != NULL) free_matrix(free2, n);
        if (free3 != NULL) free_matrix(free3, n);
        error_and_exit();
    }
}

double** load_data(const char* filename, int* n, int* dim) {
    FILE* file;
    double** data;
    int i, j;
    char line[1024];  /* Buffer to read each line from the file */
    char* ptr;

    file = fopen(filename, "r");
    if (!file) error_and_exit();

    /* Allocate memory for data matrix */
    data = (double**)malloc(*n * sizeof(double*));
    if (data == NULL) error_and_exit();

    /* Read each row of the data */
    for (i = 0; i < *n; i++) {
        data[i] = (double*)malloc(*dim * sizeof(double));
        if (data[i] == NULL) error_and_exit();

        /* Read the line and parse it */
        if (fgets(line, sizeof(line), file) == NULL) {
            printf("Failed to read row %d\n", i);
            fclose(file);
            error_and_exit();
        }
        /* Parse each value in the row */
        ptr = line;  /* Initialize pointer to the start of the line */
        for (j = 0; j < *dim; j++) {
            if (sscanf(ptr, "%lf", &data[i][j]) != 1) {
                printf("Failed to read data at row %d, column %d\n", i, j);
                fclose(file);
                error_and_exit();
            }
            /* Move the pointer to the next value by finding the comma */
            ptr = strchr(ptr, ',');
            if (ptr) ptr++;  /* Move past the comma */
        }}
    fclose(file);
    return data;
}





/* Similarity matrix (sym function) */
double** sym(double** data, int n, int dim) {
    double** A;
    int i, j, d;
    
    A = allocate_matrix(n);
    if (A == NULL) {
        printf("Memory allocation failed in sym\n");
        return NULL; 
    }

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (i == j) {
                A[i][j] = 0.0;
            } else {
                double dist_sq = 0.0;
                for (d = 0; d < dim; d++) {
                    double diff = data[i][d] - data[j][d];
                    dist_sq += diff * diff;
                }
                A[i][j] = exp(-dist_sq / 2.0);
            }
        }
    }  
    return A;
}

/* Diagonal degree matrix (ddg function) */
double** ddg(double** A, int n) {
    double** D;
    int i, j;
    
    D = allocate_matrix(n);
    if (D == NULL) {
        printf("Memory allocation failed in sym\n");
        return NULL; /*Return NULL to indicate failure*/ 
    }
    for (i = 0; i < n; i++) {
        double degree = 0.0;
        for (j = 0; j < n; j++) degree += A[i][j];
        D[i][i] = degree;
        for (j = 0; j < n; j++) {
            if (i != j) D[i][j] = 0.0;
        }
    }
    return D;
}



/* Normalized similarity matrix (norm function) */
double** norm(double** A, double** D, int n) {
    double** W;
    int i, j;

    W = allocate_matrix(n);
    if (W == NULL) {
        printf("Memory allocation failed in sym\n");
        return NULL; /* Return NULL to indicate failure */
    }
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (D[i][i] > 0 && D[j][j] > 0) {
                W[i][j] = A[i][j] / sqrt(D[i][i] * D[j][j]);
            } else {
                W[i][j] = 0.0;
            }
        }
    }
    return W;
}


/* Update H in SymNMF */
void update_H(double** W, double** H, double** new_H, int n, int k) {
    double beta = 0.5;
    int i, j, l, m;

    /* Update each element of H according to the rule */
    for (i = 0; i < n; i++) {
        for (j = 0; j < k; j++) {
            double numerator = 0.0;
            double denominator = 0.0;

            /* Calculate the numerator: (W * H) */
            for (l = 0; l < n; l++) {
                numerator += W[i][l] * H[l][j];
            }

            /* Calculate the denominator: (H * H^T * H) */
            for (l = 0; l < k; l++) {
                double temp_sum = 0.0;
                for (m = 0; m < n; m++) {
                    temp_sum += H[m][l] * H[m][j];
                }
                denominator += H[i][l] * temp_sum;
            }

            /* Update H according to the rule */
            new_H[i][j] = H[i][j] * (1 - beta + beta * (numerator / denominator));

            /* Ensure non-negativity */
            if (new_H[i][j] < 0.0) {
                new_H[i][j] = 0.0;
            }
        }}}




/* SymNMF function */
double** run_symnmf(double** W, double** H, int n, int k) {
    int iter, i, j;
    double diff;

    /* Allocate a temporary matrix to hold the updated H values each iteration */
    double** new_H = allocate_matrix(n);
    double** H_final = allocate_matrix(n); /* Move declaration to the top*/

    if (new_H == NULL || H_final == NULL) {
        printf("Memory allocation failed for new_H or H_final\n");
        if (new_H != NULL) free_matrix(new_H, n);
        if (H_final != NULL) free_matrix(H_final, n);
        return NULL;
    }
    for (iter = 0; iter < MAX_ITER; iter++) {
        diff = 0.0;

        /* Update H and store the updated values in new_H */
        update_H(W, H, new_H, n, k);

        /* Calculate the Frobenius norm squared ||H(t+1) - H(t)||_F^2 to check for convergence */
        for (i = 0; i < n; i++) {
            for (j = 0; j < k; j++) {
                double delta = new_H[i][j] - H[i][j];
                diff += delta * delta;  /* Sum of squared differences */
                H[i][j] = new_H[i][j];  /* Update H in place with new values */
            }}
        if (diff < EPSILON) break;        /* Check convergence condition: if the Frobenius norm squared is less than epsilon, stop */
    }
    /* Copy final values to H_final */
    for (i = 0; i < n; i++) {
        for (j = 0; j < k; j++) {
            H_final[i][j] = H[i][j];
        }}
    
    free_matrix(new_H, n);    /* Free the temporary new_H matrix */
    return H_final;       /* Return the new H_final matrix */
}





/* Print matrix formatted to four decimal places */
void print_matrix(double** matrix, int n) {
    int i, j;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            printf("%.4f", matrix[i][j]);
            if (j < n - 1) printf(",");
        }
        printf("\n");
    }
}

/* Processes the provided function (e.g., sym) on the data and prints the resulting matrix.
   This function also handles allocation errors for the resulting matrix.
   Parameters:
   - func: function pointer to the matrix calculation function (like sym).
   - data: the input data matrix.
   - n: number of rows/columns in the matrix.
   - dim: dimension of the input data.
*/
void process_and_print_matrix(double** (*func)(double**, int, int), double** data, int n, int dim) {
    double** result = func(data, n, dim);
    handle_allocation_error(result, data, NULL, NULL, n);
    print_matrix(result, n);
    free_matrix(result, n);
}

/* Processes and prints the diagonal degree matrix (D) based on the similarity matrix (A).
   This function calculates A using sym, then calculates D using ddg, and handles allocation errors.
   Parameters:
   - data: the input data matrix.
   - n: number of rows/columns in the matrix.
   - dim: dimension of the input data.
*/
void process_ddg(double** data, int n, int dim) {
    double** A = sym(data, n, dim);
    double** D;  
    handle_allocation_error(A, data, NULL, NULL, n);
    D = ddg(A, n);
    handle_allocation_error(D, data, A, NULL, n);
    print_matrix(D, n);
    free_matrix(A, n);
    free_matrix(D, n);
}


/* Processes and prints the normalized similarity matrix (W).
   This function calculates A using sym, calculates D using ddg, and finally calculates W using norm.
   It also handles allocation errors for each step.
   Parameters:
   - data: the input data matrix.
   - n: number of rows/columns in the matrix.
   - dim: dimension of the input data.
*/
void process_norm(double** data, int n, int dim) {
    double** A = sym(data, n, dim);
    double** D;  
    double** W;  
    handle_allocation_error(A, data, NULL, NULL, n);
    D = ddg(A, n);
    handle_allocation_error(D, data, A, NULL, n);
    W = norm(A, D, n);
    handle_allocation_error(W, data, A, D, n);
    print_matrix(W, n);
    free_matrix(A, n);
    free_matrix(D, n);
    free_matrix(W, n);
}


int main(int argc, char* argv[]) {
    char* goal;              /* Operation goal (sym, ddg, or norm) */
    char* filename;          /* Input filename containing data points */
    int n, dim;              /* Dimensions of the input data matrix */
    double** data;           /* Input data matrix */

    if (argc != 3) error_and_exit();  /* Ensure exactly 3 arguments are provided (program name, goal, filename) */

    /* Parse command-line arguments */
    goal = argv[1];
    filename = argv[2];

    /* Determine dimensions of data matrix from the file and load data */
    determine_dimensions(filename, &n, &dim);
    data = load_data(filename, &n, &dim);

    /* Perform the specified operation based on the 'goal' argument */
    if (strcmp(goal, "sym") == 0) {
        /* Process and print the similarity matrix A */
        process_and_print_matrix(sym, data, n, dim);

    } else if (strcmp(goal, "ddg") == 0) {
        /* Process and print the diagonal degree matrix D based on similarity matrix A */
        process_ddg(data, n, dim);

    } else if (strcmp(goal, "norm") == 0) {
        /* Process and print the normalized similarity matrix W */
        process_norm(data, n, dim);

    } else {
        /* If an invalid goal is provided, print an error and exit */
        free_matrix(data, n);
        error_and_exit();
    }

    /* Free the input data matrix after processing */
    free_matrix(data, n);
    return 0;
}





