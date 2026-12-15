#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuComplex.h>
#include <assert.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/transform_reduce.h>

#define MaxIteration 1000
#define Tolerance 1e-6
#define BLOCK_SIZE 256

struct ComplexNormSq {
    __device__ __host__
    double operator()(const cuDoubleComplex& z) const {
        double r = cuCreal(z);
        double m = cuCimag(z);

        return r * r + m * m;
    }
};

void __global__ MatMulKernel(const cuDoubleComplex __restrict__ *A, 
    const cuDoubleComplex __restrict__ *v, cuDoubleComplex *out, int size) {

    int x = blockDim.x * blockIdx.x + threadIdx.x;

    if (x < size) {
        cuDoubleComplex sum = make_cuDoubleComplex(0.0, 0.0);
        for (int y = 0; y < size; y++) {
            cuDoubleComplex prod = cuCmul(A[x * size + y], v[y]);
            sum = cuCadd(sum, prod);
        }
        out[x] = sum;
    }
}

void __global__ normalizeKernel(cuDoubleComplex *d_v, int size, double inv_im) {
    int x = blockDim.x * blockIdx.x + threadIdx.x;

    if (x < size) {
        d_v[x] = make_cuDoubleComplex(cuCreal(d_v[x]) * inv_im, cuCimag(d_v[x]) * inv_im);
    }
}

double normValueGPU(cuDoubleComplex *d_v, int n) {
    thrust::device_ptr<cuDoubleComplex> dev_ptr(d_v);
    double sq_sum = thrust::transform_reduce(
        dev_ptr, dev_ptr + n, ComplexNormSq(), 0.0, thrust::plus<double>()
    );
    return sqrt(sq_sum);
}

__global__ void RayleighKernel(const cuDoubleComplex* __restrict__ d_A,
                            const cuDoubleComplex* __restrict__ d_v,
                            cuDoubleComplex* __restrict__ d_block_num,
                            double* __restrict__ d_block_den,
                            int size) {
    __shared__ cuDoubleComplex s_num[BLOCK_SIZE];
    __shared__ double s_den[BLOCK_SIZE];

    int tid = threadIdx.x;
    int x = blockDim.x * blockIdx.x + threadIdx.x;

    cuDoubleComplex loc_num = make_cuDoubleComplex(0.0, 0.0);
    double loc_den = 0.0;

    if (x < size) {
        cuDoubleComplex tmp = make_cuDoubleComplex(0.0, 0.0);
        for (int y = 0; y < size; y++) {
            tmp = cuCadd(tmp, cuCmul(d_A[x * size + y], d_v[y]));
        }
        
        cuDoubleComplex vx = d_v[x];
        loc_num = cuCmul(cuConj(vx), tmp);

        double r = cuCreal(vx);
        double im = cuCimag(vx);
        loc_den = r * r + im * im;
    }

    s_num[tid] = loc_num;
    s_den[tid] = loc_den;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_num[tid] = cuCadd(s_num[tid], s_num[tid + s]);
            s_den[tid] += s_den[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_block_num[blockIdx.x] = s_num[0];
        d_block_den[blockIdx.x] = s_den[0];
    }
}

cuDoubleComplex RayleighGPU(cuDoubleComplex *d_A, cuDoubleComplex *d_v, int size) {
    cuDoubleComplex *d_block_num = NULL;
    double *d_block_den = NULL;

    int blocksPerGrid = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    cudaMalloc((void**)&d_block_num, sizeof(cuDoubleComplex) * blocksPerGrid);
    cudaMalloc((void**)&d_block_den, sizeof(double) * blocksPerGrid);

    RayleighKernel<<<blocksPerGrid, BLOCK_SIZE>>>(d_A, d_v, d_block_num, d_block_den, size);

    cuDoubleComplex* h_block_num = (cuDoubleComplex*)malloc(blocksPerGrid * sizeof(cuDoubleComplex));

    double* h_block_den = (double*)malloc(blocksPerGrid * sizeof(double));
    cudaMemcpy(h_block_num, d_block_num, blocksPerGrid * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_block_den, d_block_den, blocksPerGrid * sizeof(double), cudaMemcpyDeviceToHost);

    cuDoubleComplex total_num = make_cuDoubleComplex(0.0, 0.0);
    double total_den = 0.0;

    for (int i = 0; i < blocksPerGrid; i++) {
        total_num = cuCadd(total_num, h_block_num[i]);
        total_den += h_block_den[i];
    }

    cudaFree(d_block_num);
    cudaFree(d_block_den);
    free(h_block_num);
    free(h_block_den);

    cuDoubleComplex res = (total_den > 1e-15) ? make_cuDoubleComplex(cuCreal(total_num) / total_den,
                                    cuCimag(total_num) / total_den) : make_cuDoubleComplex(0.0, 0.0);

    return res;
}

void NormalizeGPU(cuDoubleComplex *d_v, int size) {
    double mag = normValueGPU(d_v, size);
    if (mag > 1e-15) {
        int blocksPerGrid = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;

        normalizeKernel<<<blocksPerGrid, BLOCK_SIZE>>>(d_v, size, 1.0/mag);
    }
}

void MatMulGPU(cuDoubleComplex *h_A, cuDoubleComplex *h_v, cuDoubleComplex *h_out, int size) {
    size_t matByte = (size_t) size * size * sizeof(cuDoubleComplex);
    size_t vecByte = (size_t) size * sizeof(cuDoubleComplex);

    if (h_out == NULL) {
        h_out = (cuDoubleComplex*)malloc(vecByte);
    }
    
    cuDoubleComplex *d_A, *d_v, *d_out;
    cudaMalloc((void**)&d_A, matByte);
    cudaMalloc((void**)&d_v, vecByte);
    cudaMalloc((void**)&d_out, vecByte);

    cudaMemcpy(d_A, h_A, matByte, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, vecByte, cudaMemcpyHostToDevice);

    int blocksPerGrid = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    MatMulKernel<<<blocksPerGrid, BLOCK_SIZE>>>(d_A, d_v, d_out, size);

    cudaMemcpy(h_out, d_out, vecByte, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_v);
    cudaFree(d_out);
}

__global__ void ShiftedMatMulKernel(const cuDoubleComplex* __restrict__ d_A,
                                    const cuDoubleComplex* __restrict__ d_v,
                                    cuDoubleComplex* __restrict__ d_out,
                                    cuDoubleComplex shift,
                                    int size) {
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    if (x < size) {
        cuDoubleComplex sum = make_cuDoubleComplex(0.0, 0.0);
        for (int y = 0; y < size; y++) {
            cuDoubleComplex a_xy = d_A[x * size + y];
            if (x == y) {
                a_xy = cuCsub(a_xy, shift);
            }
            sum = cuCadd(sum, cuCmul(a_xy, d_v[y]));
        }
        d_out[x] = sum;
    }
}

__global__ void DeflateKernel(cuDoubleComplex* __restrict__ d_A,
                            const cuDoubleComplex* __restrict__ d_v,
                            cuDoubleComplex eigen_value,
                            int size) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;

    if (row < size && col < size) {
        cuDoubleComplex outer = cuCmul(d_v[row], cuConj(d_v[col]));
        cuDoubleComplex delta = cuCmul(eigen_value, outer);
        d_A[row * size + col] = cuCsub(d_A[row * size + col], delta);
    }
}

void DeflateGPU(cuDoubleComplex* d_A, const cuDoubleComplex* d_v, cuDoubleComplex eigen_value, int size) {
    dim3 threads(16, 16);
    dim3 blocks((size + 15) / 16, (size + 15) / 16);
    DeflateKernel<<<blocks, threads>>>(d_A, d_v, eigen_value, size);
    cudaDeviceSynchronize();
}

cuDoubleComplex HybridNewtonGPU(cuDoubleComplex* d_A, cuDoubleComplex* d_eigenvector, int n) {
    size_t vecBytes = (size_t)n * sizeof(cuDoubleComplex);
    int blocksPerGrid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    cuDoubleComplex* h_v = (cuDoubleComplex*)malloc(vecBytes);
    for (int i = 0; i < n; i++) {
        h_v[i] = make_cuDoubleComplex(1.0, 0.0);
    }

    cuDoubleComplex *d_v = NULL, *d_Av = NULL;
    cudaMalloc((void**)&d_v, vecBytes);
    cudaMalloc((void**)&d_Av, vecBytes);
    cudaMemcpy(d_v, h_v, vecBytes, cudaMemcpyHostToDevice);
    free(h_v);

    NormalizeGPU(d_v, n);

    cuDoubleComplex lambda = make_cuDoubleComplex(0.0, 0.0);
    cuDoubleComplex lambda1 = make_cuDoubleComplex(0.0, 0.0);

    for (int iter = 0; iter < MaxIteration; iter++) {
        MatMulKernel<<<blocksPerGrid, BLOCK_SIZE>>>(d_A, d_v, d_Av, n);
        lambda = RayleighGPU(d_A, d_v, n);

        cuDoubleComplex* temp_ptr = d_v;
        d_v = d_Av;
        d_Av = temp_ptr;

        NormalizeGPU(d_v, n);

        if (cuCabs(cuCsub(lambda, lambda1)) < Tolerance) {
            break;
        }
        lambda1 = lambda;
    }

    for (int iter = 0; iter < MaxIteration; iter++) {
        cuDoubleComplex shift = lambda;

        ShiftedMatMulKernel<<<blocksPerGrid, BLOCK_SIZE>>>(d_A, d_v, d_Av, shift, n);

        cuDoubleComplex* temp_ptr = d_v;
        d_v = d_Av;
        d_Av = temp_ptr;

        NormalizeGPU(d_v, n);
        lambda = RayleighGPU(d_A, d_v, n);

        if (cuCabs(cuCsub(lambda, lambda1)) < Tolerance) {
            break;
        }
        lambda1 = lambda;
    }

    cudaMemcpy(d_eigenvector, d_v, vecBytes, cudaMemcpyDeviceToDevice);

    cudaFree(d_v);
    cudaFree(d_Av);

    return lambda;
}


int main() {
    int n = 4;  
    int k = 3;  

    size_t matBytes = (size_t)n * n * sizeof(cuDoubleComplex);
    size_t vecBytes = (size_t)n * sizeof(cuDoubleComplex);

    cuDoubleComplex* h_A = (cuDoubleComplex*)malloc(matBytes);
    cuDoubleComplex* h_eigvec = (cuDoubleComplex*)malloc(vecBytes);

    cuDoubleComplex sample[4][4] = {
        {make_cuDoubleComplex(6.0,  0.0), make_cuDoubleComplex(1.0,  2.0), make_cuDoubleComplex(0.5, -1.0), make_cuDoubleComplex(0.0,  0.5)},
        {make_cuDoubleComplex(1.0, -2.0), make_cuDoubleComplex(5.0,  0.0), make_cuDoubleComplex(1.5,  0.5), make_cuDoubleComplex(1.0,  0.0)},
        {make_cuDoubleComplex(0.5,  1.0), make_cuDoubleComplex(1.5, -0.5), make_cuDoubleComplex(4.0,  0.0), make_cuDoubleComplex(0.5, -1.5)},
        {make_cuDoubleComplex(0.0, -0.5), make_cuDoubleComplex(1.0,  0.0), make_cuDoubleComplex(0.5,  1.5), make_cuDoubleComplex(5.0,  0.0)}
    };

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            h_A[i * n + j] = sample[i][j];
        }
    }

    cuDoubleComplex *d_A = NULL, *d_eigvec = NULL;
    cudaMalloc((void**)&d_A, matBytes);
    cudaMalloc((void**)&d_eigvec, vecBytes);
    cudaMemcpy(d_A, h_A, matBytes, cudaMemcpyHostToDevice);

    for (int idx = 0; idx < k; idx++) {
        cuDoubleComplex eigen_val = HybridNewtonGPU(d_A, d_eigvec, n);

        cudaMemcpy(h_eigvec, d_eigvec, vecBytes, cudaMemcpyDeviceToHost);

        printf("Eigenvalue #%d: %.6f %+.6fi  (|lambda| = %.6f)\n",
                idx + 1,
                cuCreal(eigen_val),
                cuCimag(eigen_val),
                cuCabs(eigen_val));

        printf("Eigenvector #%d: [ ", idx + 1);
        for (int j = 0; j < n; j++) {
            printf("%.4f%+.4fi%s",
                    cuCreal(h_eigvec[j]),
                    cuCimag(h_eigvec[j]),
                    (j < n - 1) ? ", " : " ");
        }
        printf("]\n\n");

        if (idx < k - 1) {
            DeflateGPU(d_A, d_eigvec, eigen_val, n);
        }
    }

    cudaFree(d_A);
    cudaFree(d_eigvec);
    free(h_A);
    free(h_eigvec);

    return 0;
}

