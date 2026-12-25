#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <vector>
#include "inference.cuh"

int main(int argc, char** argv)
{
    if (argc == 1)
    {
        std::cout << BATCH_SIZE << ' ' << TEMP << '\n';
        return 0;
    }

    if (argc != 4) return 1;
    auto network = NetworkFactory(argv[1]);
    if (!network) return 1;

    std::vector<float> batch(BATCH_SIZE * INPUT_CHANNELS * BOARD_SIZE * BOARD_SIZE);
    std::ifstream input(argv[2], std::ios::binary);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    input.read(reinterpret_cast<char*>(batch.data()), batch.size() * sizeof(float));
    network->Forward(batch.data());

    for (auto status : {cudaGetLastError(), cudaDeviceSynchronize()})
    {
        if (status != cudaSuccess)
        {
            std::cerr << cudaGetErrorString(status) << '\n';
            return 1;
        }
    }

    std::ofstream output(argv[3], std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    auto write = [&](const auto& data) {
        output.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    };
    write(network->value_output_);
    write(network->policy_output_);
    output.close();
}
