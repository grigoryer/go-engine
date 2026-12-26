#include "../engine/src/global.hpp"
#include "../engine/src/inference.cuh"
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <array>
#include <memory>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

constexpr int WARMUP_COUNT = 10;
constexpr int BATCH_COUNT = 512;
static_assert(WARMUP_COUNT <= BATCH_COUNT, "Warmpup is batches exceed regular batches");


constexpr size_t BOARD_AREA = BOARD_SIZE * BOARD_SIZE;
using Position = std::array<float, BOARD_AREA * INPUT_CHANNELS>;
using Batch = std::array<Position, BATCH_SIZE>;


int main(int argc, char* argv[])
{
    auto inference_batches = std::make_unique<std::array<Batch, BATCH_COUNT>>();

    std::mt19937 mt(42);
    std::uniform_int_distribution<int> stone_dist(0, 2);
    std::uniform_int_distribution<int> side_dist(0, 1);

    for (auto& batch : *inference_batches)
    {
        for (auto& position : batch)
        {
            for (size_t i = 0; i < BOARD_AREA; ++i)
            {
                const int stone = stone_dist(mt);

                position[i] = (stone == 1);
                position[i + BOARD_AREA] = (stone == 2);
            }

            std::fill(position.begin() + (2 * BOARD_AREA), position.end(), side_dist(mt));
        }
    }
    
    std::string weight_path{};
    
    if (argc > 1)
    {
        weight_path = argv[1];
    }

    auto network = NetworkFactory(weight_path);

    if (!network) { return 1; }

    // warmup.
    for (int i{}; i < WARMUP_COUNT; ++i)
    {
        network->Forward((*inference_batches)[i][0].data());
        //network->PrintLatestForward();
    }

    // profile test.
    cudaProfilerStart();
    network->Forward((*inference_batches)[0][0].data());
    cudaProfilerStop();


    // speed test
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float elapsed_ms{};

    cudaEventRecord(start);
    for (const auto& batch : *inference_batches)
    {
        network->Forward(batch[0].data());
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    const int total_positions = BATCH_COUNT * BATCH_SIZE;
    std::cout << std::fixed << std::setprecision(3)
          << "\n\nInference Statistics \n"
          << "Batch size:           " << BATCH_SIZE << '\n'
          << "Batch count:          " << BATCH_COUNT << '\n'
          << "Total positions:      " << total_positions << '\n'
          << "Total time:           " << elapsed_ms << " ms\n"
          << "Time per batch:       " << elapsed_ms / BATCH_COUNT << " ms\n"
          << "Time per position:    " << elapsed_ms * 1000.0 / total_positions << " us\n"
          << "Batches per second:   " << BATCH_COUNT * 1000.0 / elapsed_ms << '\n'
          << "Positions per second: " << total_positions * 1000.0 / elapsed_ms << '\n'
          << "\n";

    return 0;
}
