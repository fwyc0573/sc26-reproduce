// Exercise the CUDA event recording and wait used by the Qwen device-order reader.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void write_sample(int* address, int value) { *address = value; }

static void launch(const char* name, cudaStream_t stream, int* address, int value) {
    nvtxRangePushA(name);
    write_sample<<<1, 1, 0, stream>>>(address, value);
    check(cudaGetLastError());
    nvtxRangePop();
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--build") == 0) {
        std::printf("CUDART_VERSION=%d\n", CUDART_VERSION);
        return 0;
    }
    check(cudaSetDevice(0));
    cudaStream_t producer, consumer, other;
    cudaEvent_t event;
    for (auto stream : {&producer, &consumer, &other})
        check(cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    int* values;
    check(cudaMalloc(&values, 8 * sizeof(int)));
    launch("sample:warm", producer, values, 0);
    check(cudaDeviceSynchronize());

    launch("sample:flagged:source", producer, values, 1);
    check(cudaEventRecordWithFlags(event, producer, cudaEventRecordDefault));
    check(cudaStreamWaitEvent(consumer, event, 0));
    launch("sample:flagged:sink", consumer, values + 1, 2);
    check(cudaDeviceSynchronize());

    launch("sample:overwritten:source", producer, values + 2, 3);
    check(cudaEventRecordWithFlags(event, producer, cudaEventRecordDefault));
    // Join orders the second host submission before the wait, without a device wait.
    std::thread recorder([&] {
        check(cudaSetDevice(0));
        nvtxRangePushA("sample:foreign_record");
        check(cudaEventRecord(event, other));
        nvtxRangePop();
    });
    recorder.join();
    check(cudaStreamWaitEvent(consumer, event, 0));
    launch("sample:overwritten:sink", consumer, values + 3, 4);
    check(cudaDeviceSynchronize());

    launch("sample:unlinked:source", producer, values + 4, 5);
    launch("sample:unlinked:sink", consumer, values + 5, 6);
    check(cudaDeviceSynchronize());
    launch("sample:same:source", producer, values + 6, 7);
    launch("sample:same:sink", producer, values + 7, 8);
    int host[8];
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, values, sizeof host, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 8; ++i) if (host[i] != i + 1) return EXIT_FAILURE;
    std::puts("eight device writes verified; no Qwen workload executed");
    check(cudaFree(values));
    check(cudaEventDestroy(event));
    for (auto stream : {producer, consumer, other}) check(cudaStreamDestroy(stream));
    return 0;
}
