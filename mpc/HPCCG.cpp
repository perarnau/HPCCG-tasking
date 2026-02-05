//@HEADER
// ************************************************************************
//
//               HPCCG: Simple Conjugate Gradient Benchmark Code
//                 Copyright (2006) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// BSD 3-Clause License
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice, this
//   list of conditions and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
//
// * Neither the name of the copyright holder nor the names of its
//   contributors may be used to endorse or promote products derived from
//   this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Questions? Contact Michael A. Heroux (maherou@sandia.gov)
//
// ************************************************************************
//@HEADER
/////////////////////////////////////////////////////////////////////////

// Routine to compute an approximate solution to Ax = b where:
// A - known matrix stored as an HPC_Sparse_Matrix struct
// b - known right hand side vector
// x - On entry is initial guess, on exit new approximate solution
// max_iter - Maximum number of iterations to perform, even if
//            tolerance is not met.
// tolerance - Stop and assert convergence if norm of residual is <=
//             to tolerance.
// niters - On output, the number of iterations actually performed.

/////////////////////////////////////////////////////////////////////////

// ABOUT MPC TASK IMPLEMENTATION
//
//  You can define one of these preprocessor variable to modify application behaviour
//      - DEPENDENCY_PREALLOC - preallocate dependences
//      - DEPENDENCY_BLOCK - dependency on blocks instead of scalar
//      - DEPENDENCY_FILTERING - filter dependency redundancy

#if !defined(DEPENDENCY_PREALLOC) && defined(DEPENDENCY_FILTERING)
# error You must define 'DEPENDENCY_PREALLOC' when using 'DEPENDENCY_FILTERING'
#endif

#include <cassert>
#include <iostream>
#include <map>
using std::cerr;
using std::cout;
using std::endl;
#include <cmath>
#include <cstring>
#include <unistd.h>
#include "HPCCG.hpp"
#include "mytimer.hpp"

#ifdef USING_MPC
# include <mpc_omp.h>
#endif

#define MIN(X, Y) ((X) < (Y) ? (X) : (Y))
extern Index_t T1;   /* number of tasks per operations */
Index_t BS;          /* operations block size */

extern Index_t T2; /* number of subtasks per spmv */
Index_t SBS;       /* sub-operations block size */

/* precomputed dependencies */
# ifdef DEPENDENCY_PREALLOC
static mpc_omp_task_dependency_t * deps_SPMV;
# endif /* DEPENDENCY_PREALLOC */

/* openmpi global variables */

#ifdef USING_MPI
# include <mpi.h>
#endif

# ifdef USING_OMPI
#  include "tampi_wait.h"
#  define OMP_MPI_SHARED ompi_mpi_comm_world, ompi_mpi_double, ompi_mpi_op_sum
# elif USING_MPICH
#  include "tampi_wait.h"
#  define OMP_MPI_SHARED stdout
# else
#  define OMP_MPI_SHARED stdout
# endif

# ifdef TRACE
char TASK_LABEL[MPC_OMP_TASK_LABEL_MAX_LENGTH];
#  define SET_LABEL(...)    do {\
                                snprintf(TASK_LABEL, MPC_OMP_TASK_LABEL_MAX_LENGTH, __VA_ARGS__);   \
                                mpc_omp_task_label(TASK_LABEL);                                     \
                            } while(0)
# else  /* TRACE */
#  define SET_LABEL(...)
# endif /* TRACE */

char hostname[64];
int rank;

# ifdef USING_MPI

# ifdef DEPENDENCY_PREALLOC
static mpc_omp_task_dependency_t * deps_Recv;
static mpc_omp_task_dependency_t * deps_Send;
# endif /* DEPENDENCY_PREALLOC */

static inline void
__deps_init_recv(   mpc_omp_task_dependency_t * dependency,
                    HPC_Sparse_Matrix * A, double * x,
                    int i, int offset)
{
    Index_t n_recv = A->recv_length[i];
    Index_t j;
# ifdef DEPENDENCY_BLOCK
    dependency->addrs_size  = n_recv / BS + (n_recv % BS != 0);
    dependency->addrs       = (void **)malloc(sizeof(void *) * dependency->addrs_size);
    for (j = 0; j < n_recv; j += BS)
    {
        dependency->addrs[j / BS] = (void *)(x + (A->local_nrow + offset + j) / BS * BS);
    }
# else /* DEPENDENCY_BLOCK */
    dependency->addrs_size = n_recv;
    dependency->addrs       = (void **)malloc(sizeof(void *) * dependency->addrs_size);
    for (j = 0; j < n_recv; ++j)
    {
        dependency->addrs[j] = (void *)(x + A->local_nrow + offset + j);
    }
# endif /* DEPENDENCY_BLOCK */
    dependency->type = MPC_OMP_TASK_DEP_OUT;
}

static inline void
__deps_deinit_recv(mpc_omp_task_dependency_t * dependency)
{
    free(dependency->addrs);
}

static inline void
__deps_init_send(   mpc_omp_task_dependency_t * dependency,
                    HPC_Sparse_Matrix * A, double * x,
                    int i, int offset)
{
    dependency->type = MPC_OMP_TASK_DEP_IN;

    Index_t j;
# ifdef DEPENDENCY_FILTERING
    std::map<Index_t, bool> blocks;
# else /* DEPENDENCY_FILTERING */
    dependency->addrs_size = A->send_length[i];
    dependency->addrs = (void **)malloc(sizeof(void *) * dependency->addrs_size);
# endif /* DEPENDENCY_FILTERING */
    for (j = 0; j < A->send_length[i] ; ++j)
    {
# ifdef DEPENDENCY_BLOCK
        Index_t index = A->elements_to_send[offset + j] / BS * BS;
# else /* DEPENDENCY_BLOCK */
        Index_t index = A->elements_to_send[offset + j];
# endif /* DEPENDENCY_BLOCK */
# ifdef DEPENDENCY_FILTERING
        if (blocks.count(index)) continue;
        blocks[index] = true;
# else /* DEPENDENCY_FILTERING */
        dependency->addrs[j] = (void *) (x + index);
# endif /* DEPENDENCY_FILTERING */
    }

# ifdef DEPENDENCY_FILTERING
    dependency->addrs_size = blocks.size();
    dependency->addrs = (void **)malloc(sizeof(void *) * dependency->addrs_size);
    j = 0;
    for (std::map<Index_t, bool>::iterator it = blocks.begin(); it != blocks.end(); ++it)
    {
        dependency->addrs[j++] = (void *)(x + it->first);
    }
# endif /* DEPENDENCY_FILTERING */
    assert(j == dependency->addrs_size);
}

static inline void
__deps_deinit_send(mpc_omp_task_dependency_t * dependency)
{
    free(dependency->addrs);
}

# endif /* USING_MPI */


static inline void
__deps_init_spmv(   mpc_omp_task_dependency_t * deps,
                    Index_t t1, Index_t t2,
                    HPC_Sparse_Matrix * A,
                    const double * const x,
                    double * const y)
{
    /* boundaries */
    Index_t n = A->local_nrow;
    Index_t begin = t1 * BS + t2 * SBS;
    Index_t end = MIN(n, MIN((t1 + 1) * BS, begin + SBS));

# ifdef DEPENDENCY_BLOCK
    /* INOUTSET */
    mpc_omp_task_dependency_t * inoutset = deps + 0;
    inoutset->type = MPC_OMP_TASK_DEP_INOUTSET;
    inoutset->addrs_size = 1;
    inoutset->addrs = (void **)malloc(sizeof(void *) * inoutset->addrs_size);
    inoutset->addrs[0] = (void *) (y + t1 * BS);
# else /* DEPENDENCY_BLOCK */
    /* OUT */
    mpc_omp_task_dependency_t * out = deps + 0;
    out->type = MPC_OMP_TASK_DEP_OUT;
    out->addrs_size = end - begin;
    out->addrs = (void **)malloc(sizeof(void *) * out->addrs_size);
# endif /* DEPENDENCY_BLOCK */

    /* IN */
    mpc_omp_task_dependency_t * in = deps + 1;
    in->type = MPC_OMP_TASK_DEP_IN;

# ifdef DEPENDENCY_FILTERING
    std::map<Index_t, bool> blocks;
    unsigned redundancy = 0;
# else /* DEPENDENCY_FILTERING */
    Index_t ndeps = 0;
# endif /* DEPENDENCY_FILTERING */
    Index_t i;
    for (i = begin ; i < end; ++i)
    {
        const Index_t cur_nnz = A->nnz_in_row[i];
# ifndef DEPENDENCY_FILTERING
        ndeps += cur_nnz;
# else
        const Index_t * const cur_inds = A->ptr_to_inds_in_row[i];
        Index_t j;
        for (j = 0; j < cur_nnz; ++j)
        {
            Index_t index = cur_inds[j] / BS * BS;
            if (blocks.count(index))
            {
                ++redundancy;
                continue;
            }
            blocks[index] = true;
        }
# endif /* DEPENDENCY_FILTERING */
    }

    Index_t k = 0;
# ifdef DEPENDENCY_FILTERING
    printf("redundancy=%d for %lu real deps\n", redundancy, blocks.size());
    in->addrs_size = blocks.size();
    in->addrs = (void **)malloc(sizeof(void *) * in->addrs_size);
    for (std::map<Index_t, bool>::iterator it = blocks.begin(); it != blocks.end(); ++it)
        in->addrs[k++] = (void *)(x + it->first);
# else /* DEPENDENCY_FILTERING */
    in->addrs_size = ndeps;
    in->addrs = (void **)malloc(sizeof(void *) * in->addrs_size);
    for (i = begin ; i < end; ++i)
    {
# ifndef DEPENDENCY_BLOCK
        out->addrs[i - begin] = (void *) (y + i);
# endif
        const Index_t * const cur_inds = A->ptr_to_inds_in_row[i];
        const Index_t cur_nnz = A->nnz_in_row[i];
        Index_t j;
        for (j = 0; j < cur_nnz; ++j)
        {
# ifdef DEPENDENCY_BLOCK
            in->addrs[k++] = (void *) (x + (cur_inds[j] / BS * BS));
# else /* DEPENDENCY_BLOCK */
            in->addrs[k++] = (void *) (x + cur_inds[j]);
# endif /* DEPENDENCY_BLOCK */
        }
    }
# endif /* DEPENDENCY_FILTERING */
    assert(k == in->addrs_size);
}

static inline void
__deps_deinit_spmv(mpc_omp_task_dependency_t * deps)
{
    free(deps[0].addrs);
    free(deps[1].addrs);
}

#ifdef DEPENDENCY_PREALLOC

static void
__deps_deinit(HPC_Sparse_Matrix * A)
{
    Index_t i;
# ifdef USING_MPI
    /* __exchange_externals */
    for (i = 0; i < A->num_send_neighbors; ++i)
        __deps_deinit_recv(deps_Recv + i);
    free(deps_Recv);

    for (i = 0; i < A->num_send_neighbors; ++i)
        __deps_deinit_send(deps_Send + i);
    free(deps_Send);
# endif /* USING_MPI */

    /* SPMV */
    for (i = 0 ; i < T1 * T2 ; ++i)
        __deps_deinit_spmv(deps_SPMV + 2*i);
    free(deps_SPMV);
}

static void
__deps_init(HPC_Sparse_Matrix * A, double * x, double * y)
{
#ifdef USING_MPI
    /* __exchange_externals */
    assert(!deps_Recv);
    deps_Recv = (mpc_omp_task_dependency_t *)malloc(sizeof(mpc_omp_task_dependency_t) * A->num_send_neighbors);
    assert(deps_Recv);
    Index_t offset = 0;
    Index_t i;
    for (i = 0; i < A->num_send_neighbors; ++i)
    {
        SET_LABEL("__exchange_externals_deps_init(recv)");
        # pragma omp task default(none) firstprivate(A, x, i, offset) shared(BS, deps_Recv)
        {
            __deps_init_recv(deps_Recv + i, A, x, i, offset);
        }
        offset += A->recv_length[i];
    }

    /* deps_Send */
    assert(!deps_Send);
    deps_Send = (mpc_omp_task_dependency_t *) malloc(sizeof(mpc_omp_task_dependency_t) * A->num_send_neighbors);
    assert(deps_Send);
    offset = 0;
    for (i = 0; i < A->num_send_neighbors; ++i)
    {
        SET_LABEL("__exchange_externals_deps_init(send)");
        # pragma omp task default(none)     \
            firstprivate(A, x, offset, i)   \
            shared(deps_Send, BS)
        {
            __deps_init_send(deps_Send + i, A, x, i, offset);
        }
        offset += A->send_length[i];
    }
# endif /* USING_MPI */

    /** SPMV */
    assert(!deps_SPMV);
    deps_SPMV = (mpc_omp_task_dependency_t *) malloc(sizeof(mpc_omp_task_dependency_t) * 2*T1*T2);
    assert(deps_SPMV);
    Index_t t1;
    for (t1 = 0 ; t1 < T1 ; ++t1)
    {
        Index_t t2;
        for (t2 = 0 ; t2 < T2 ; ++t2)
        {
            SET_LABEL("__HPC_sparsemv_deps_init");
            # pragma omp task default(none) firstprivate(A, x, y, t1, t2)   \
                                            shared(deps_SPMV, T1, T2)
            {
                mpc_omp_task_dependency_t * deps = deps_SPMV + 2*(t1*T2+t2);
                __deps_init_spmv(deps, t1, t2, A, x, y);
            }
        }
    }
    # pragma omp taskwait
}

#endif /* DEPENDENCY_PREALLOC */


#ifdef USING_MPI

static inline void
wait_req(MPI_Request * req)
{
    MPI_Status status;
# ifdef USING_TAMPI
    int err = TAMPI_Wait(req, &status);
# else /* USING_TAMPI */
    int err = MPI_Wait(req, &status);
# endif /* USING_TAMPI */

    if (err == MPI_ERR_IN_STATUS)
    {
        assert(status.MPI_ERROR == MPI_SUCCESS);
    }
    else
    {
        assert(err == MPI_SUCCESS);
    }
}

void
exchange_externals(HPC_Sparse_Matrix * A, double * x)
{
    //
    //  first post receives, these are immediate receives
    //  Do not wait for result to come, will do that at the
    //  wait call below.
    //

    //
    // Externals are at end of locals
    //

    // Post receives first
    Index_t offset = 0;
    Index_t i;
    for (i = 0; i < A->num_send_neighbors; ++i)
    {
# ifdef DEPENDENCY_PREALLOC
        mpc_omp_task_dependencies(deps_Recv + i, 1);
# else
        mpc_omp_task_dependency_t deps;
        __deps_init_recv(&deps, A, x, i, offset);
        mpc_omp_task_dependencies(&deps, 1);
# endif /* DEPENDENCY_PREALLOC */
        SET_LABEL("recv");
        mpc_omp_task_fiber();
        # pragma omp task untied default(none)  \
            firstprivate(A, x, offset, i)       \
            shared(OMP_MPI_SHARED)
        {
#if defined(TRACE) && defined(USING_OMPI)
            MPC_OMP_TASK_TRACE_RECV(A->recv_length[i], 0, A->neighbors[i], 0, 0);
#endif /* TRACE */
            MPI_Request req;
            MPI_Irecv(x + A->local_nrow + offset, A->recv_length[i], MPI_DOUBLE, A->neighbors[i], (Index_t)0, MPI_COMM_WORLD, &req);
            wait_req(&req);
        }
# ifndef DEPENDENCY_PREALLOC
        free(deps.addrs);
# endif /* DEPENDENCY_PREALLOC */
        offset += A->recv_length[i];
    }

    //
    // Send to each neighbor
    //
    offset = 0;
    for (i = 0; i < A->num_send_neighbors; ++i)
    {
# ifdef DEPENDENCY_PREALLOC
        mpc_omp_task_dependencies(deps_Send + i, 1);
# else
        mpc_omp_task_dependency_t deps;
        __deps_init_send(&deps, A, x, i, offset);
        mpc_omp_task_dependencies(&deps, 1);
# endif /* DEPENDENCY_PREALLOC */

        SET_LABEL("send");
        mpc_omp_task_fiber();
        # pragma omp task untied priority(1) default(none)  \
            firstprivate(A, x, offset, i)                   \
            shared(OMP_MPI_SHARED)                          \
            depend(out: A->send_buffer[offset])
        {
            //
            // Fill up send buffer
            //
            Index_t j;
            for (j = 0; j < A->send_length[i] ; ++j)
            {
                A->send_buffer[offset + j] = x[A->elements_to_send[offset + j]];
            }
#if defined(TRACE) && defined(USING_OMPI)
            MPC_OMP_TASK_TRACE_SEND(A->send_length[i], 0, A->neighbors[i], 0, 0);
#endif
            MPI_Request req;
            MPI_Isend(A->send_buffer + offset, A->send_length[i], MPI_DOUBLE, A->neighbors[i], (Index_t)0, MPI_COMM_WORLD, &req);
            wait_req(&req);
        }
        offset += A->send_length[i];
    }
}
#endif  // USING_MPI

int
HPC_sparsemv(
        HPC_Sparse_Matrix * A,
        const double * const x,
        double * const y)
{
    Index_t t1;
    for (t1 = 0 ; t1 < T1 ; ++t1)
    {
        // empty previous inoutset list
        // mpc_omp_task_dependency_reset(y + t1*BS);

        Index_t t2;
        for (t2 = 0 ; t2 < T2 ; ++t2)
        {
            SET_LABEL("SPMV");
# ifdef DEPENDENCY_PREALLOC
            mpc_omp_task_dependencies(deps_SPMV + 2*(t1*T2+t2), 2);
# else
            mpc_omp_task_dependency_t deps[2];
            __deps_init_spmv(deps, t1, t2, A, x, y);
            mpc_omp_task_dependencies(deps, 2);
# endif /* DEPENDENCY_PREALLOC */
            # pragma omp task default(none) firstprivate(A, x, y, t1, t2) shared(BS, SBS)
            {
                Index_t n = A->local_nrow;
                Index_t begin = t1 * BS + t2 * SBS;
                Index_t end = MIN(n, MIN((t1 + 1) * BS, begin + SBS));
                Index_t i;
                for (i = begin ; i < end; ++i)
                {
                    double sum = 0.0;
                    const double * const cur_vals = A->ptr_to_vals_in_row[i];
                    const Index_t * const cur_inds = A->ptr_to_inds_in_row[i];
                    const Index_t cur_nnz = A->nnz_in_row[i];
                    Index_t j;
                    for (j = 0; j < cur_nnz; j++)
                    {
                        sum += cur_vals[j] * x[cur_inds[j]];
                    }
                    y[i] = sum;
                }
            }
# ifndef DEPENDENCY_PREALLOC
            __deps_deinit_spmv(deps);
# endif /*DEPENDENCY_PREALLOC */
        }
    }

# ifdef DEPENDENCY_BLOCK
    /* empty tasks for transitive reduction */
    for (t1 = 0 ; t1 < T1 ; ++t1)
    {
        # pragma omp task depend(inout: y[t1 * BS])
        {}
    }
# endif /* DEPENDENCY_BLOCK */

    return 0;
}

int
waxpby(const int n,
        const double alpha,
        const double * const x,
        const double beta,
        const double * const y,
        double * const w)
{
    if (alpha == 1.0)
    {
        for (int i = 0; i < n; i++)
            w[i] = x[i] + beta * y[i];
    }
    else if (beta == 1.0)
    {
        for (int i = 0; i < n; i++)
            w[i] = alpha * x[i] + y[i];
    }
    else
    {
        for (int i = 0; i < n; i++)
            w[i] = alpha * x[i] + beta * y[i];
    }
    return (0);
}

# ifdef CUSTOM_HASH

static uintptr_t
HPCCG_dependencies_hash_func(void * addr)
{
# if defined(HASH_0)
    return 0;
# elif defined(HASH_PTR)
    return ((uintptr_t) addr) >> 3;
# elif defined(HASH_SBS)
    return (uintptr_t) addr / (sizeof(double) * SBS);
# endif
}
# endif

static void
HPCCG_single(HPC_Sparse_Matrix * A,
        const double * const b,
        double * const x,
        const int max_iter,
        const double tolerance,
        int & niters,
        double & normr,
        double * times)
{
#ifdef USING_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
# ifdef TRACE
    MPC_OMP_TASK_TRACE_RANK(0, rank);
# endif
#else
    Index_t rank = 0;  // Serial case (not using MPI)
#endif
    gethostname(hostname, sizeof(hostname));
    printf("hostname=%s\n", hostname);

    Index_t nrow = A->local_nrow;
    Index_t ncol = A->local_ncol;

    double * r = new double[nrow];
    double * p = new double[ncol];  // In parallel case, A is rectangular
    double * Ap = new double[nrow];

    // compute block size
    Index_t n = nrow;
    BS = std::ceil((double)n / (double)T1);
    SBS = std::ceil((double)BS / (double)T2);
    if (rank == 0) printf("T1=" Index_t_FORMAT  "\n", T1);
    if (rank == 0) printf("T2=" Index_t_FORMAT  "\n", T2);
    if (rank == 0) printf("BS=" Index_t_FORMAT  "\n", BS);
    if (rank == 0) printf("SBS=" Index_t_FORMAT "\n", SBS);
    normr = 0.0;

# ifdef CUSTOM_HASH
    mpc_omp_task_dependencies_hash_func(HPCCG_dependencies_hash_func);
# endif /* CUSTOM_HASH */

    Index_t print_freq = max_iter / 10;
    if (print_freq > 50)
        print_freq = 50;
    if (print_freq < 1)
        print_freq = 1;

    double t0 = mytimer();  // Start timing right away

    double rtrans;
    double * rtrans_per_block = (double *) malloc(sizeof(double) * T1);
    void * rtrans_addr[1] = { &rtrans };
    mpc_omp_task_dependency_t rtrans_dep;
    rtrans_dep.type         = MPC_OMP_TASK_DEP_INOUTSET;
    rtrans_dep.addrs        = rtrans_addr;
    rtrans_dep.addrs_size   = 1;

    double beta;
    double * beta_per_block = (double *) malloc(sizeof(double) * T1);
    void * beta_addr[1] = { &beta };
    mpc_omp_task_dependency_t beta_dep;
    beta_dep.type       = MPC_OMP_TASK_DEP_INOUTSET;
    beta_dep.addrs      = beta_addr;
    beta_dep.addrs_size = 1;

# ifdef DEPENDENCY_PREALLOC
    __deps_init(A, p, Ap);
# endif /* DEPENDENCY_PREALLOC */

    double t_end = 0.0;
    double t1 = mytimer();
    double dt2 = t1 - t0;

    //waxpby(nrow, 1.0, x, 0.0, x, p)
    Index_t bs;
    for (bs = 0; bs < n; bs += BS)
    {
        SET_LABEL("waxpby");
        # define TASK task default(none) firstprivate(bs) shared(p, x, ncol, BS, n)
        # ifdef DEPENDENCY_BLOCK
        #  pragma omp TASK depend(in: x[bs]) depend(out: p[bs])
        # else
        #  pragma omp TASK                              \
             depend(iterator(i=bs:bs+BS),  in: x[i])    \
             depend(iterator(i=bs:bs+BS), out: p[i])
        # endif /* DEPENDENCY_BLOCK */
        {
            waxpby(MIN(bs + BS, n) - bs, 1.0, x + bs, 0.0, x + bs, p + bs);
        }
        # undef TASK
    }

    HPC_sparsemv(A, p, Ap);

    // waxpby(nrow, 1.0, b, -1.0, Ap, r)
    for (bs = 0; bs < n; bs += BS)
    {
        SET_LABEL("waxpby");
        # define TASK task default(none) firstprivate(bs) shared(BS, r, b, Ap, n)
        # ifdef DEPENDENCY_BLOCK
        #  pragma omp TASK depend(in: b[bs], Ap[bs]) depend(out: r[bs])
        # else
        #  pragma omp TASK                                  \
            depend(iterator(i=bs:bs+BS), in: b[i], Ap[bs])  \
            depend(iterator(i=bs:bs+BS), out: r[i])
        # endif /* DEPENDENCY_BLOCK */
        {
            waxpby(MIN(bs + BS, n) - bs, 1.0, b + bs, -1.0, Ap + bs, r + bs);
        }
        # undef TASK
    }

    // ddot(nrow, r, r, &rtrans, t4)
    for (bs = 0; bs < n; bs += BS)
    {
        mpc_omp_task_dependencies(&rtrans_dep, 1);  /* inoutset: rtrans */
        SET_LABEL("dot");
        # define TASK task default(none) firstprivate(bs) shared(BS, n, r, rtrans_per_block)
        # ifdef DEPENDENCY_BLOCK
        #  pragma omp TASK depend(in: b[bs], Ap[bs]) depend(in: r[bs])
        # else
        #  pragma omp TASK depend(iterator(i=bs:bs+BS), in: r[i])
        # endif /* DEPENDENCY_BLOCK */
        {
            Index_t end = MIN(bs + BS, n);
            Index_t i;
            rtrans_per_block[bs/BS] = 0;
            for (i = bs; i < end; ++i)
            {
                rtrans_per_block[bs/BS] += r[i] * r[i];
            }
        }
        # undef TASK
    }

    // MPI reduce to get partial sum from every ranks
    SET_LABEL("residual");
    # pragma omp task untied priority(1) default(none)                              \
        shared(rtrans, normr, r, cout, rank, OMP_MPI_SHARED, T1, rtrans_per_block)  \
        depend(inout: rtrans)                                                       \
        depend(out: normr)
    {
        Index_t t1;
        rtrans = 0;
        for (t1 = 0 ; t1 < T1 ; ++t1)
        {
            rtrans += rtrans_per_block[t1];
        }
#ifdef USING_MPI
# if defined(TRACE) && defined(USING_OMPI)
        MPC_OMP_TASK_TRACE_ALLREDUCE(1, 0, 0, 0);
# endif /* TRACE */
        MPI_Allreduce(MPI_IN_PLACE, &rtrans, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif /* USING_MPI */

        normr = sqrt(rtrans);
        if (rank == 0)
        {
            cout << "Initial Residual = " << normr << endl;
        }
    }

#ifdef USING_MPI
    exchange_externals(A, p);
#endif

    /* wrap iterations within a taskgroup, for cancellation */
    # pragma omp taskgroup
    {
        // start iterations
        volatile Index_t continu = 1;
        Index_t k;
        for (k = 1; k < max_iter && continu; ++k)
        {
            if (k == 1)
            {
                // waxpby(nrow, 1.0, r, 0.0, r, p)
                for (bs = 0; bs < n; bs += BS)
                {
                    SET_LABEL("waxpby");
                    # define TASK task default(none) firstprivate(bs) shared(p, r, BS, n)
                    # ifdef DEPENDENCY_BLOCK
                    #  pragma omp TASK depend(in: r[bs]) depend(out: p[bs])
                    # else
                    #  pragma omp TASK                          \
                        depend(iterator(i=bs:bs+BS),  in: r[i]) \
                        depend(iterator(i=bs:bs+BS), out: p[i])
                    # endif /* DEPENDENCY_BLOCK */
                    {
                        waxpby(MIN(bs + BS, n) - bs, 1.0, r + bs, 0.0, r + bs, p + bs);
                    }
                    # undef TASK
                }
            }
            else
            {
                for (bs = 0; bs < n; bs += BS)
                {
                    mpc_omp_task_dependencies(&rtrans_dep, 1);
                    SET_LABEL("dot");
                    # define TASK task default(none) firstprivate(bs) shared(rtrans, r, BS, n, rtrans_per_block)
                    # ifdef DEPENDENCY_BLOCK
                    #  pragma omp TASK depend(in: r[bs])
                    # else
                    #  pragma omp TASK depend(iterator(i=bs:bs+BS), in: r[i])
                    # endif /* DEPENDENCY_BLOCK */
                    {
                        Index_t end = MIN(bs + BS, n);
                        Index_t i;
                        rtrans_per_block[bs/BS] = 0;
                        for (i = bs; i < end; ++i)
                        {
                            rtrans_per_block[bs/BS] += r[i] * r[i];
                        }
                    }
                    # undef TASK
                }

                // MPI reduce to get partial sum from every ranks
                SET_LABEL("residual");
                # pragma omp task untied priority(1) default(none)              \
                    firstprivate(k)                                             \
                    shared(beta, rtrans, OMP_MPI_SHARED, rtrans_per_block, T1)  \
                    depend(inout: rtrans)                                       \
                    depend(out: beta)
                {
                    double oldrtrans = rtrans;

                    Index_t t1;
                    rtrans = 0;
                    for (t1 = 0 ; t1 < T1 ; ++t1)
                    {
                        rtrans += rtrans_per_block[t1];
                    }
#ifdef USING_MPI
# if defined(TRACE) && defined(USING_OMPI)
                    MPC_OMP_TASK_TRACE_ALLREDUCE(1, 0, 0, 0);
# endif /* TRACE */
                    MPI_Allreduce(MPI_IN_PLACE, &rtrans, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif /* USING_MPI */
                    beta = rtrans / oldrtrans;
                }

                // waxpby(nrow, 1.0, r, beta, p, p)
                for (bs = 0; bs < n; bs += BS)
                {
                    SET_LABEL("waxpby");
                    # define TASK task default(none) firstprivate(bs) shared(p, r, beta, BS, n)
                    # ifdef DEPENDENCY_BLOCK
                    #  pragma omp TASK depend(in: r[bs], beta) depend(out: p[bs])
                    # else
                    #  pragma omp TASK  depend(in: beta)                        \
                                        depend(iterator(i=bs:bs+BS),  in: r[i]) \
                                        depend(iterator(i=bs:bs+BS), out: p[i])
                    # endif /* DEPENDENCY_BLOCK */
                    {
                        waxpby(MIN(bs + BS, n) - bs, 1.0, r + bs, beta, p + bs, p + bs);
                    }
                    # undef TASK
                }
            }

            // update_normr(rank, k, print_freq, max_iter, tolerance, normr, rtrans, continu)
            SET_LABEL("check");
            # pragma omp task default(none)                         \
                firstprivate(k)                                     \
                shared(                                             \
                    normr, rtrans, continu, tolerance, print_freq,  \
                    max_iter, cout, rank, niters, t_end             \
                )                                                   \
                depend(in: rtrans)                                  \
                depend(out: normr, continu)
            {
                niters = k;
                normr = sqrt(rtrans);
                continu = normr > tolerance;
                if (rank == 0 && (k % print_freq == 0 || k + 1 == max_iter))
                {
                    cout << "Iteration=" << k << " Residual=" << normr << " Tolerance=" << tolerance << endl;
                }
                if (!continu)
                {
                    t_end = mytimer();
                    # pragma omp cancel taskgroup
                }
            }

#ifdef USING_MPI
            exchange_externals(A, p);
#endif

            HPC_sparsemv(A, p, Ap);

            // ddot(nrow, p, Ap, beta);
            for (bs = 0 ; bs < n ; bs += BS)
            {
                mpc_omp_task_dependencies(&beta_dep, 1);    /* inoutset: beta */
                SET_LABEL("dot");
                # define TASK task default(none) firstprivate(bs) shared(p, Ap, beta, n, BS, beta_per_block)
                # ifdef DEPENDENCY_BLOCK
                #  pragma omp TASK depend(in: p[bs], Ap[bs])
                # else
                #  pragma omp TASK depend(iterator(i=bs:bs+BS), in: p[i], Ap[i])
                # endif /* DEPENDENCY_BLOCK */
                {
                    Index_t end = MIN(bs + BS, n);
                    Index_t i;
                    beta_per_block[bs/BS] = 0;
                    for (i = bs; i < end; ++i)
                    {
                        beta_per_block[bs/BS] += p[i] * Ap[i];
                    }
                }
                # undef TASK
            }

            // (3/3) - ddot(nrow, p, Ap, beta);
            // MPI reduce to get partial sum from every ranks
            SET_LABEL("dot-reduction");
            # pragma omp task untied priority(1) default(none)              \
                shared(beta, rtrans, OMP_MPI_SHARED, beta_per_block, T1)    \
                depend(inout: beta)                                         \
                depend(in: rtrans)
            {
                Index_t t1;
                beta = 0;
                for (t1 = 0 ; t1 < T1 ; ++t1)
                {
                    beta += beta_per_block[t1];
                }
#ifdef USING_MPI
# if defined(TRACE) && defined(USING_OMPI)
                MPC_OMP_TASK_TRACE_ALLREDUCE(1, 0, 0, 0);
# endif /* TRACE */
                MPI_Allreduce(MPI_IN_PLACE, &beta, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif /* USING_MPI */
                beta = rtrans / beta;
            }

            // waxpby(nrow, 1.0, x, beta,  p, x)
            for (bs = 0; bs < n; bs += BS)
            {
                SET_LABEL("waxpby");
                # define TASK task default(none) firstprivate(bs) shared(x, beta, p, BS, n)
                # ifdef DEPENDENCY_BLOCK
                #  pragma omp TASK depend(in: p[bs], beta) depend(out: x[bs])
                # else
                #  pragma omp TASK  depend(in: beta)                        \
                                    depend(iterator(i=bs:bs+BS),  in: p[i]) \
                                    depend(iterator(i=bs:bs+BS), out: x[i])
                # endif /* DEPENDENCY_BLOCK */
                {
                    waxpby(MIN(bs + BS, n) - bs, 1.0, x + bs, beta, p + bs, x + bs);
                }
                # undef TASK
            }

            // waxpby(nrow, 1.0, r, -beta, Ap, r)
            for (bs = 0; bs < n; bs += BS)
            {
                SET_LABEL("waxpby");
                # define TASK task default(none) firstprivate(bs) shared(r, beta, Ap, BS, n)
                # ifdef DEPENDENCY_BLOCK
                #  pragma omp TASK depend(in: Ap[bs], beta) depend(out: r[bs])
                # else
                #  pragma omp TASK  depend(in: beta)                            \
                                    depend(iterator(i=bs:bs+BS),  in: Ap[i])    \
                                    depend(iterator(i=bs:bs+BS), out: r[i])
                # endif /* DEPENDENCY_BLOCK */
                {
                    waxpby(MIN(bs + BS, n) - bs, 1.0, r + bs, -beta, Ap + bs, r + bs);
                }
                # undef TASK
            }
        } /* for k */

        double dt1 = mytimer() - t1;
        # pragma omp taskwait
        if (t_end == 0.0) t_end = mytimer();
        double dt_cancel = mytimer() - t_end;

        // Store times
        times[0] = t_end - t1;      // Total time. All done...
        times[1] = -1;              // ddot time
        times[2] = -1;              // waxpby time
        times[3] = -1;              // sparsemv time
        times[4] = -1;              // AllReduce time
#ifdef USING_MPI
        times[5] = -1;  // exchange boundary time
#endif
        times[7] = dt1;  // graph generation
        times[8] = dt2;  // dependencies precomputation
        times[9] = dt_cancel; // time to cancel tasks

    } /* taskgroup */

# ifdef DEPENDENCY_PREALLOC
    __deps_deinit(A);
# endif /* DEPENDENCY_PREALLOC */
    free(rtrans_per_block);
    free(beta_per_block);
    delete[] p;
    delete[] Ap;
    delete[] r;
}

int
HPCCG(HPC_Sparse_Matrix * A,
        const double * const b,
        double * const x,
        const int max_iter,
        const double tolerance,
        int & niters,
        double & normr,
        double * times)
{
    # pragma omp parallel default(shared)
    {
# ifdef TRACE
        mpc_omp_task_trace_begin();
# endif /* TRACE */
        # pragma omp single
        {
            HPCCG_single(A, b, x, max_iter, tolerance, niters, normr, times);
        }
# ifdef TRACE
        mpc_omp_task_trace_end();
        # pragma omp barrier
# endif /* TRACE */
    }
    return 0;
}
