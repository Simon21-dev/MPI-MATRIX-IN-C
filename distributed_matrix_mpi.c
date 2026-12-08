/*
 * Distributed Matrix Multiplication Using MPI in C
 *
 * Based on the uploaded Python program:
 *   A (3 x 4) multiplied by B (4 x 4) produces C (3 x 4).
 *
 * The root process distributes rows of A using MPI_Scatterv,
 * broadcasts B using MPI_Bcast, and gathers result rows using
 * MPI_Gatherv. Uneven row distribution is supported.
 */

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define ROWS_A 3
#define COLS_A 4
#define COLS_B 4

int main(int argc, char *argv[])
{
    int rank, size;
    int A[ROWS_A][COLS_A] = {
        {1, 2, 3, 4},
        {5, 6, 7, 8},
        {9, 10, 11, 12}
    };

    int B[COLS_A][COLS_B] = {
        {1, 2, 3, 4},
        {5, 6, 7, 8},
        {9, 10, 11, 12},
        {13, 14, 15, 16}
    };

    int C[ROWS_A][COLS_B];
    int *send_counts = NULL;
    int *send_displs = NULL;
    int *recv_counts = NULL;
    int *recv_displs = NULL;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Calculate how many rows each process receives. */
    int base_rows = ROWS_A / size;
    int remainder = ROWS_A % size;
    int local_rows = base_rows + (rank < remainder ? 1 : 0);

    int *local_A = malloc((size_t)(local_rows > 0 ? local_rows : 1)
                          * COLS_A * sizeof(int));
    int *local_C = malloc((size_t)(local_rows > 0 ? local_rows : 1)
                          * COLS_B * sizeof(int));

    if (local_A == NULL || local_C == NULL) {
        fprintf(stderr, "Process %d: memory allocation failed.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == 0) {
        send_counts = malloc((size_t)size * sizeof(int));
        send_displs = malloc((size_t)size * sizeof(int));
        recv_counts = malloc((size_t)size * sizeof(int));
        recv_displs = malloc((size_t)size * sizeof(int));

        if (!send_counts || !send_displs || !recv_counts || !recv_displs) {
            fprintf(stderr, "Root process: memory allocation failed.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        int row_offset = 0;
        for (int p = 0; p < size; p++) {
            int rows_for_process = base_rows + (p < remainder ? 1 : 0);

            send_counts[p] = rows_for_process * COLS_A;
            send_displs[p] = row_offset * COLS_A;

            recv_counts[p] = rows_for_process * COLS_B;
            recv_displs[p] = row_offset * COLS_B;

            row_offset += rows_for_process;
        }

        printf("Matrix A (%d x %d):\n", ROWS_A, COLS_A);
        for (int i = 0; i < ROWS_A; i++) {
            for (int j = 0; j < COLS_A; j++)
                printf("%4d", A[i][j]);
            printf("\n");
        }

        printf("\nMatrix B (%d x %d):\n", COLS_A, COLS_B);
        for (int i = 0; i < COLS_A; i++) {
            for (int j = 0; j < COLS_B; j++)
                printf("%4d", B[i][j]);
            printf("\n");
        }
    }

    /* Distribute rows of A among all processes. */
    MPI_Scatterv(
        rank == 0 ? &A[0][0] : NULL,
        send_counts,
        send_displs,
        MPI_INT,
        local_A,
        local_rows * COLS_A,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    /* Send the complete matrix B to every process. */
    MPI_Bcast(&B[0][0], COLS_A * COLS_B, MPI_INT, 0, MPI_COMM_WORLD);

    printf("Process %d is calculating %d row(s).\n", rank, local_rows);

    /* Multiply the assigned rows of A by matrix B. */
    for (int i = 0; i < local_rows; i++) {
        for (int j = 0; j < COLS_B; j++) {
            int sum = 0;
            for (int k = 0; k < COLS_A; k++) {
                sum += local_A[i * COLS_A + k] * B[k][j];
            }
            local_C[i * COLS_B + j] = sum;
        }
    }

    /* Gather all partial result rows at the root process. */
    MPI_Gatherv(
        local_C,
        local_rows * COLS_B,
        MPI_INT,
        rank == 0 ? &C[0][0] : NULL,
        recv_counts,
        recv_displs,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    if (rank == 0) {
        printf("\nResult Matrix C = A x B:\n");
        for (int i = 0; i < ROWS_A; i++) {
            for (int j = 0; j < COLS_B; j++)
                printf("%6d", C[i][j]);
            printf("\n");
        }
    }

    free(local_A);
    free(local_C);

    if (rank == 0) {
        free(send_counts);
        free(send_displs);
        free(recv_counts);
        free(recv_displs);
    }

    MPI_Finalize();
    return 0;
}
