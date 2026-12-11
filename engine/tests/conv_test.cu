#include "../src/inference.cu"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>

__global__ void ConvReference(
    const float* I, float* P, int height, int width)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    float sum = 0.0f;

    for (int row = -1; row <= 1; ++row)
    {
        for (int col = -1; col <= 1; ++col)
        {
            int iy = y + row;
            int ix = x + col;

            if (iy >= 0 && iy < height &&
                ix >= 0 && ix < width)
            {
                sum += I[iy * width + ix] *
                       kernel[row + 1][col + 1];
            }
        }
    }

    P[y * width + x] = sum;
}

template<int tile_size>
void RunTest(int height, int width)
{
    int size = height * width;
    size_t bytes = size * sizeof(float);

    std::vector<float> I(size);
    std::vector<float> P(size);
    std::vector<float> expected(size);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& val : I)
        val = dist(gen);

    float filter[3][3];

    for (auto& row : filter)
        for (auto& val : row)
            val = dist(gen);

    cudaMemcpyToSymbol(kernel, filter, sizeof(filter));

    float *d_I, *d_P, *d_expected;

    cudaMalloc(&d_I, bytes);
    cudaMalloc(&d_P, bytes);
    cudaMalloc(&d_expected, bytes);

    cudaMemcpy(d_I, I.data(), bytes, cudaMemcpyHostToDevice);

    dim3 block(tile_size, tile_size);
    dim3 grid(
        (width + tile_size - 1) / tile_size,
        (height + tile_size - 1) / tile_size
    );

    // Reference
    ConvReference<<<grid, block>>>(
        d_I, d_expected, height, width
    );

    // Warm-up
    ConvFilter<tile_size><<<grid, block>>>(
        d_I, d_P, 1, height, width
    );

    cudaDeviceSynchronize();

    // Benchmark optimized kernel
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    constexpr int iterations = 100;

    cudaEventRecord(start);

    for (int i = 0; i < iterations; ++i)
    {
        ConvFilter<tile_size><<<grid, block>>>(
            d_I, d_P, 1, height, width
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= iterations;

    // Compare results
    cudaMemcpy(P.data(), d_P, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(expected.data(), d_expected, bytes,
               cudaMemcpyDeviceToHost);

    int errors = 0;

    for (int i = 0; i < size; ++i)
    {
        if (!std::isfinite(P[i]) ||
            !std::isfinite(expected[i]) ||
            std::abs(P[i] - expected[i]) > 1e-5f)
        {
            ++errors;
        }
    }

    std::cout << "Image: " << height << "x" << width
              << " | Tile: " << tile_size
              << " | " << (errors == 0 ? "PASS" : "FAIL")
              << " | Errors: " << errors
              << " | Time: " << ms << " ms\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_I);
    cudaFree(d_P);
    cudaFree(d_expected);
}

int main()
{
    // Correctness
    RunTest<4>(4, 4);
    RunTest<4>(8, 8);
    RunTest<4>(5, 7);
    RunTest<8>(10, 12);
    RunTest<16>(128, 256);

    // Performance
    RunTest<8>(1024, 1024);
    RunTest<16>(1024, 1024);
    RunTest<32>(1024, 1024);

    RunTest<8>(4096, 4096);
    RunTest<16>(4096, 4096);
    RunTest<32>(4096, 4096);

    // go board sizes
    RunTest<8>(9, 9);
    RunTest<16>(13, 13);
    RunTest<32>(19, 19);
}
