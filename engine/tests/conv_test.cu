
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

    int filter_id = blockIdx.z;
    int board_size = height * width;

    if (x >= width || y >= height)
        return;

    float sum = 0.0f;

    for (int channel_id = 0;
         channel_id < CHANNEL_COUNT;
         ++channel_id)
    {
        for (int row = -1; row <= 1; ++row)
        {
            for (int col = -1; col <= 1; ++col)
            {
                int iy = y + row;
                int ix = x + col;

                if (iy >= 0 && iy < height &&
                    ix >= 0 && ix < width)
                {
                    sum +=
                        I[channel_id * board_size +
                          iy * width + ix] *
                        body_filters[filter_id][channel_id]
                                    [row + 1][col + 1];
                }
            }
        }
    }

    P[filter_id * board_size + y * width + x] = sum;
}

template<int tile_size>
void RunTest(int height, int width)
{
    int board_size = height * width;
    int size = board_size * CHANNEL_COUNT;
    size_t bytes = size * sizeof(float);

    std::vector<float> I(size);
    std::vector<float> P(size);
    std::vector<float> expected(size);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& val : I)
        val = dist(gen);

    float filters[CHANNEL_COUNT][CHANNEL_COUNT]
                 [KERNEL_SIZE][KERNEL_SIZE];

    for (auto& output_channel : filters)
        for (auto& input_channel : output_channel)
            for (auto& row : input_channel)
                for (auto& val : row)
                    val = dist(gen);

    cudaMemcpyToSymbol(
        body_filters, filters, sizeof(filters)
    );

    float *d_I, *d_P, *d_expected;

    cudaMalloc(&d_I, bytes);
    cudaMalloc(&d_P, bytes);
    cudaMalloc(&d_expected, bytes);

    cudaMemcpy(
        d_I, I.data(), bytes, cudaMemcpyHostToDevice
    );

    dim3 block(tile_size, tile_size);

    dim3 grid(
        (width + tile_size - 1) / tile_size,
        (height + tile_size - 1) / tile_size,
        CHANNEL_COUNT
    );

    // Reference
    ConvReference<<<grid, block>>>(
        d_I, d_expected, height, width
    );

    // Warm-up
    ConvLayer<tile_size><<<grid, block>>>(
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
        ConvLayer<tile_size><<<grid, block>>>(
            d_I, d_P, 1, height, width
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= iterations;

    // Compare results
    cudaMemcpy(
        P.data(), d_P, bytes, cudaMemcpyDeviceToHost
    );

    cudaMemcpy(
        expected.data(), d_expected, bytes,
        cudaMemcpyDeviceToHost
    );

    int errors = 0;
    float max_error = 0.0f;

    for (int i = 0; i < size; ++i)
    {
        float error = std::abs(P[i] - expected[i]);

        if (error > max_error)
            max_error = error;

        if (!std::isfinite(P[i]) ||
            !std::isfinite(expected[i]) ||
            error > 1e-5f)
        {
            ++errors;

            if (errors <= 3)
            {
                int channel = i / board_size;
                int y = (i % board_size) / width;
                int x = i % width;

                std::cout
                    << "Mismatch: channel=" << channel
                    << " y=" << y
                    << " x=" << x
                    << " | Got: " << P[i]
                    << " | Expected: " << expected[i]
                    << '\n';
            }
        }
    }

    std::cout << "Image: " << height << "x" << width
              << " | Channels: " << CHANNEL_COUNT
              << " | Tile: " << tile_size
              << " | " << (errors == 0 ? "PASS" : "FAIL")
              << " | Errors: " << errors
              << " | Max error: " << max_error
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

    // 9x9 Go
    RunTest<4>(9, 9);
    RunTest<8>(9, 9);
    RunTest<16>(9, 9);

    // 13x13 Go
    RunTest<4>(13, 13);
    RunTest<8>(13, 13);
    RunTest<16>(13, 13);

    // 19x19 Go
    RunTest<4>(19, 19);
    RunTest<8>(19, 19);
    RunTest<16>(19, 19);
    RunTest<32>(19, 19);
}
