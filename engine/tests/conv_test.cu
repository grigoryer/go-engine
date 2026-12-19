
#include "../src/inference.cu"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <iomanip>

__global__ void ConvReference(
    const float* I, float* P, int height, int width)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    int board_id = blockIdx.z / CHANNEL_COUNT;
    int filter_id = blockIdx.z % CHANNEL_COUNT;

    int board_size = height * width;
    int board_offset = board_id * CHANNEL_COUNT * board_size;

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
                        I[board_offset +
                          channel_id * board_size +
                          iy * width + ix] *
                        body_filters[filter_id][channel_id]
                                    [row + 1][col + 1];
                }
            }
        }
    }

    P[blockIdx.z * board_size + y * width + x] = sum;
}

void CompareResults(
    const std::vector<float>& P,
    const std::vector<float>& expected,
    int height,
    int width,
    const char* label)
{
    int board_size = height * width;
    int errors = 0;
    float max_error = 0.0f;

    for (size_t i = 0; i < P.size(); ++i)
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
                int board_id =
                    i / (CHANNEL_COUNT * board_size);

                int channel =
                    (i / board_size) % CHANNEL_COUNT;

                int y = (i % board_size) / width;
                int x = i % width;

                std::cout
                    << "Mismatch: board=" << board_id
                    << " channel=" << channel
                    << " y=" << y
                    << " x=" << x
                    << " | Got: " << P[i]
                    << " | Expected: " << expected[i]
                    << '\n';
            }
        }
    }

    std::cout << label
              << " | " << (errors == 0 ? "PASS" : "FAIL")
              << " | Errors: " << errors
              << " | Max error: " << max_error
              << '\n';
}

template<int tile_size>
void RunTest(int height, int width, int batch_size)
{
    int board_size = height * width;
    int board_elements = board_size * CHANNEL_COUNT;

    size_t size =
        static_cast<size_t>(board_elements) * batch_size;

    size_t bytes = size * sizeof(float);

    std::vector<float> I(size);
    std::vector<float> P_batched(size);
    std::vector<float> P_sequential(size);
    std::vector<float> expected(size);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Randomize all boards independently
    for (auto& val : I)
        val = dist(gen);

    // Same weights for every board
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

    float *d_I;
    float *d_P_batched;
    float *d_P_sequential;
    float *d_expected;

    cudaMalloc(&d_I, bytes);
    cudaMalloc(&d_P_batched, bytes);
    cudaMalloc(&d_P_sequential, bytes);
    cudaMalloc(&d_expected, bytes);

    cudaMemcpy(
        d_I, I.data(), bytes, cudaMemcpyHostToDevice
    );

    dim3 block(tile_size, tile_size);

    dim3 grid_single(
        (width + tile_size - 1) / tile_size,
        (height + tile_size - 1) / tile_size,
        CHANNEL_COUNT
    );

    dim3 grid_batched(
        (width + tile_size - 1) / tile_size,
        (height + tile_size - 1) / tile_size,
        CHANNEL_COUNT * batch_size
    );

    // Reference: process boards independently
    for (int b = 0; b < batch_size; ++b)
    {
        int offset = b * board_elements;

        ConvReference<<<grid_single, block>>>(
            d_I + offset,
            d_expected + offset,
            height, width
        );
    }

    // Warm-up: batched
    ConvLayer<tile_size><<<grid_batched, block>>>(
        d_I, d_P_batched, 1, height, width
    );

    // Warm-up: sequential
    for (int b = 0; b < batch_size; ++b)
    {
        int offset = b * board_elements;

        ConvLayer<tile_size><<<grid_single, block>>>(
            d_I + offset,
            d_P_sequential + offset,
            1, height, width
        );
    }

    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    constexpr int iterations = 100;

    // -----------------------------------------
    // Benchmark batched execution
    // -----------------------------------------

    cudaEventRecord(start);

    for (int i = 0; i < iterations; ++i)
    {
        ConvLayer<tile_size><<<grid_batched, block>>>(
            d_I, d_P_batched, 1, height, width
        );
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float batched_ms;
    cudaEventElapsedTime(&batched_ms, start, stop);
    batched_ms /= iterations;

    // -----------------------------------------
    // Benchmark sequential execution
    // -----------------------------------------

    cudaEventRecord(start);

    for (int i = 0; i < iterations; ++i)
    {
        for (int b = 0; b < batch_size; ++b)
        {
            int offset = b * board_elements;

            ConvLayer<tile_size><<<grid_single, block>>>(
                d_I + offset,
                d_P_sequential + offset,
                1, height, width
            );
        }
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float sequential_ms;
    cudaEventElapsedTime(&sequential_ms, start, stop);
    sequential_ms /= iterations;

    // -----------------------------------------
    // Copy results
    // -----------------------------------------

    cudaMemcpy(
        P_batched.data(), d_P_batched,
        bytes, cudaMemcpyDeviceToHost
    );

    cudaMemcpy(
        P_sequential.data(), d_P_sequential,
        bytes, cudaMemcpyDeviceToHost
    );

    cudaMemcpy(
        expected.data(), d_expected,
        bytes, cudaMemcpyDeviceToHost
    );

    // -----------------------------------------
    // Correctness
    // -----------------------------------------

    std::cout << "\n========================================\n";

    std::cout << "Board: " << height << "x" << width
              << " | Channels: " << CHANNEL_COUNT
              << " | Tile: " << tile_size
              << " | Batch: " << batch_size
              << '\n';

    CompareResults(
        P_sequential, expected,
        height, width, "Sequential"
    );

    CompareResults(
        P_batched, expected,
        height, width, "Batched"
    );

    // -----------------------------------------
    // Performance
    // -----------------------------------------

    std::cout << std::fixed << std::setprecision(6);

    std::cout
        << "Sequential total:     "
        << sequential_ms << " ms\n"

        << "Batched total:        "
        << batched_ms << " ms\n"

        << "Sequential per board: "
        << sequential_ms / batch_size << " ms\n"

        << "Batched per board:    "
        << batched_ms / batch_size << " ms\n"

        << "Sequential boards/s:  "
        << batch_size * 1000.0f / sequential_ms << '\n'

        << "Batched boards/s:     "
        << batch_size * 1000.0f / batched_ms << '\n'

        << "Batching speedup:     "
        << sequential_ms / batched_ms << "x\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_I);
    cudaFree(d_P_batched);
    cudaFree(d_P_sequential);
    cudaFree(d_expected);
}

int main()
{
    // Correctness with irregular dimensions
    RunTest<4>(5, 7, 3);
    RunTest<8>(10, 12, 5);

    // Batch sizes
    int batches[] = {
        1, 2, 4, 8, 16, 32, 64, 128, 256
    };

    // 9x9 Go
    for (int batch : batches)
    {
        RunTest<4>(9, 9, batch);
        RunTest<8>(9, 9, batch);
        RunTest<16>(9, 9, batch);
    }

    // 13x13 Go
    for (int batch : batches)
    {
        RunTest<4>(13, 13, batch);
        RunTest<8>(13, 13, batch);
        RunTest<16>(13, 13, batch);
    }

    // 19x19 Go
    for (int batch : batches)
    {
        RunTest<4>(19, 19, batch);
        RunTest<8>(19, 19, batch);
        RunTest<16>(19, 19, batch);
        RunTest<32>(19, 19, batch);
    }
}
