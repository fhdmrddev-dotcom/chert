// xgpu_lat: round-trip latency of handing an activation vector between two GPUs without P2P (GeForce on Windows).
// A: cudaMemcpy through pinned host memory + cross-device events (what a normal split engine does)
// B: kernels on both GPUs exchange through mapped pinned host memory and spin on a flag (no CPU in the loop)
// Run with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<a>,<b>. All spins are bounded.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static constexpr int N = 2048;  // floats per message (one 2048-wide activation)

__global__ void touch(float * v, int n, float k) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) v[i] = v[i] * 0.5f + k;
}

// B: one block per side. side 0 starts: writes msg, raises flag=seq; side 1 waits flag, copies, answers ack=seq.
__global__ void pingpong(volatile float * msg, volatile int * flag, volatile int * ack, float * local, int side, int iters,
                         int * timeouts) {
    const int t = threadIdx.x;
    __shared__ int ok;
    for (int it = 1; it <= iters; ++it) {
        if (side == 0) {
            for (int i = t; i < N; i += blockDim.x) msg[i] = local[i] + it;
            __threadfence_system();
            __syncthreads();
            if (t == 0) {
                *flag = it;
                __threadfence_system();
                long long spins = 0;
                while (*ack != it && ++spins < 300000) {}
                ok = spins < 300000;
            }
            __syncthreads();
        } else {
            if (t == 0) {
                long long spins = 0;
                while (*flag != it && ++spins < 300000) {}
                ok = spins < 300000;
            }
            __syncthreads();
            for (int i = t; i < N; i += blockDim.x) local[i] = msg[i];
            __syncthreads();
            if (t == 0) {
                __threadfence_system();
                *ack = it;
                __threadfence_system();
            }
        }
        if (!ok) {
            if (t == 0) atomicAdd(timeouts, 1);
            return;
        }
    }
}

int main() {
    int nd = 0;
    CK(cudaGetDeviceCount(&nd));
    if (nd < 2) { printf("need 2 visible GPUs\n"); return 1; }
    cudaDeviceProp p0, p1;
    CK(cudaGetDeviceProperties(&p0, 0));
    CK(cudaGetDeviceProperties(&p1, 1));
    printf("GPU A: %s (bus %d)   GPU B: %s (bus %d)\n", p0.name, p0.pciBusID, p1.name, p1.pciBusID);
    int can = 0;
    cudaDeviceCanAccessPeer(&can, 0, 1);
    printf("peer access A->B: %s\n", can ? "yes" : "no");

    // ---------- A: memcpy + events, A->host->B then B->host->A
    float *dA, *dB, *h;
    cudaStream_t sA, sB;
    cudaEvent_t eA, eB;
    CK(cudaSetDevice(0)); CK(cudaMalloc(&dA, N * 4)); CK(cudaMemset(dA, 0, N * 4)); CK(cudaStreamCreate(&sA));
    CK(cudaEventCreateWithFlags(&eA, cudaEventDisableTiming));
    CK(cudaSetDevice(1)); CK(cudaMalloc(&dB, N * 4)); CK(cudaMemset(dB, 0, N * 4)); CK(cudaStreamCreate(&sB));
    CK(cudaEventCreateWithFlags(&eB, cudaEventDisableTiming));
    CK(cudaHostAlloc(&h, N * 4, cudaHostAllocPortable));
    const int ITA = 2000;
    for (int pass = 0; pass < 2; ++pass) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITA; ++i) {
            CK(cudaSetDevice(0));
            touch<<<1, 256, 0, sA>>>(dA, N, 1.0f);
            CK(cudaMemcpyAsync(h, dA, N * 4, cudaMemcpyDeviceToHost, sA));
            CK(cudaEventRecord(eA, sA));
            CK(cudaSetDevice(1));
            CK(cudaStreamWaitEvent(sB, eA, 0));
            CK(cudaMemcpyAsync(dB, h, N * 4, cudaMemcpyHostToDevice, sB));
            touch<<<1, 256, 0, sB>>>(dB, N, 2.0f);
            CK(cudaMemcpyAsync(h, dB, N * 4, cudaMemcpyDeviceToHost, sB));
            CK(cudaEventRecord(eB, sB));
            CK(cudaSetDevice(0));
            CK(cudaStreamWaitEvent(sA, eB, 0));
            CK(cudaMemcpyAsync(dA, h, N * 4, cudaMemcpyHostToDevice, sA));
        }
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(sA));
        const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / ITA;
        if (pass) printf("A  memcpy+events   round trip %.1f us  (one way ~%.1f us)\n", us, us / 2);
    }

    // ---------- B: mapped host memory + flag spin, persistent kernels on both GPUs
    float * hmsg;
    int * hflag;
    CK(cudaHostAlloc(&hmsg, N * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&hflag, 64 * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    for (int i = 0; i < 64; ++i) hflag[i] = 0;
    float *mA, *mB;
    int *fA, *fB, *toA, *toB;
    CK(cudaHostGetDevicePointer(&mA, hmsg, 0));
    CK(cudaHostGetDevicePointer(&fA, hflag, 0));
    mB = mA;
    fB = fA;  // portable + UVA: same pointer valid on both devices
    CK(cudaSetDevice(0)); CK(cudaMalloc(&toA, 4)); CK(cudaMemset(toA, 0, 4));
    CK(cudaSetDevice(1)); CK(cudaMalloc(&toB, 4)); CK(cudaMemset(toB, 0, 4));
    const int ITB = 20000;
    CK(cudaSetDevice(1));
    pingpong<<<1, 256, 0, sB>>>(mB, fB, fB + 32, dB, 1, ITB, toB);
    CK(cudaSetDevice(0));
    auto t0 = std::chrono::steady_clock::now();
    pingpong<<<1, 256, 0, sA>>>(mA, fA, fA + 32, dA, 0, ITB, toA);
    CK(cudaStreamSynchronize(sA));
    const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / ITB;
    CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(sB));
    int ta = 0, tb = 0;
    CK(cudaSetDevice(0)); CK(cudaMemcpy(&ta, toA, 4, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(1)); CK(cudaMemcpy(&tb, toB, 4, cudaMemcpyDeviceToHost));
    printf("B  mapped+spin     round trip %.1f us  (one way ~%.1f us), timeouts A %d B %d\n", us, us / 2, ta, tb);
    printf("   (B includes the %d-float payload each way through host memory)\n", N);
    return 0;
}
