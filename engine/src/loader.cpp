#include <fstream>
#include <iostream>
#include <array>
#include "global.hpp"
#include <cstddef>  // std::byte, std::to_integer
#include <iomanip>  // std::hex
#include <string>
#include <memory>
#include <optional>
#include "loader.hpp"

// #ifdef USE_CUDA
//    // cuda shader here.
#include "inference.cuh"
// #elif USE_METAL
//     // cuda shader here.
//     // metal should go here.
// #else
//     #error "No GPU backend selected"
// #endif
    

[[nodiscard]] std::optional<GONN::SectionTable> GONN::ProcessNetworkHead(std::ifstream& weights)
{
    // check magic
    std::array<char, GONN::MAGIC_SIZE> magic{};
    uint32_t format_version{};
    uint32_t nn_board_size{};
    uint32_t input_channels{};
    uint32_t hidden_channels{};
    uint32_t nn_depth{};
    uint32_t stem_kernel_size{};
    uint32_t conv1_size{};
    uint32_t conv2_size{};
    uint32_t conv3_size{};
    bool conv_bias_on{};
    uint8_t dtype{};
    uint16_t section_count{};
    uint32_t table_offset{};
    GONN::SectionTable section_table{}; 


    uint64_t read_errors = 0;
    read_errors |= uint64_t{!ReadBinary(weights, magic)} << 0;
    read_errors |= uint64_t{!ReadBinary(weights, format_version)} << 1;
    read_errors |= uint64_t{!ReadBinary(weights, nn_board_size)} << 2;
    read_errors |= uint64_t{!ReadBinary(weights, input_channels)} << 3;
    read_errors |= uint64_t{!ReadBinary(weights, hidden_channels)} << 4;
    read_errors |= uint64_t{!ReadBinary(weights, nn_depth)} << 5;
    read_errors |= uint64_t{!ReadBinary(weights, stem_kernel_size)} << 6;
    read_errors |= uint64_t{!ReadBinary(weights, conv1_size)} << 7;
    read_errors |= uint64_t{!ReadBinary(weights, conv2_size)} << 8;
    read_errors |= uint64_t{!ReadBinary(weights, conv3_size)} << 9;
    read_errors |= uint64_t{!ReadBinary(weights, conv_bias_on)} << 10;
    read_errors |= uint64_t{!ReadBinary(weights, dtype)} << 11;
    read_errors |= uint64_t{!ReadBinary(weights, section_count)} << 12;
    read_errors |= uint64_t{!ReadBinary(weights, table_offset)} << 13;

    if (read_errors != 0)
    {
        std::cerr << "Header read errors: 0x" << std::hex << read_errors << std::dec << '\n';
        return std::nullopt;
    }

    // ERROR CHECKS!
    // magic
    if (magic != GONN::MAGIC_KEY) 
    {
        std::cerr << "Weights did not match magic";
        return std::nullopt;;
    }


    read_errors |= uint64_t{nn_board_size != BOARD_SIZE} << 0;
    read_errors |= uint64_t{input_channels != INPUT_CHANNELS} << 1;
    read_errors |= uint64_t{hidden_channels != CHANNEL_COUNT} << 2;
    read_errors |= uint64_t{nn_depth != NN_DEPTH} << 3;
    read_errors |= uint64_t{stem_kernel_size != STEM_KERNEL_SIZE} << 4;
    read_errors |= uint64_t{conv1_size != KERNEL_SIZE} << 5;
    read_errors |= uint64_t{conv2_size != KERNEL_SIZE} << 6;
    read_errors |= uint64_t{conv3_size != 1} << 7;

    if (read_errors)
    {
        std::cerr << "Incompatible network architecture: 0x" << std::hex << read_errors << std::dec << '\n';
        return std::nullopt;
    }

    if (conv_bias_on)
    {
        std::cerr << "Convolution bias must be disabled\n";
        return std::nullopt;
    }

    // table needs to be at 48, and not inside the header.
    if (table_offset != GONN::HEADER_SIZE)
    {
        std::cerr << "Invalid section table offset\n";
        return std::nullopt;
    }

    if (section_count != GONN::SECTION_COUNT)
    {
        std::cerr << "Unexpected section count\n";
        return std::nullopt;
    }

    if (!ReadBinary(weights, section_table))
    {
        std::cerr << "Failed to read section table\n";
        return std::nullopt;
    }


    // Checks passed print
    std::cout << "Neural Net Information\n";
    std::cout << "Magic:             ";
    for (char ch : magic) { std::cout << ch; }
    std::cout << '\n';
    std::cout << "Format Version:    " << format_version << '\n';
    std::cout << "Board Size:        " << nn_board_size << '\n';
    std::cout << "Input Channels:    " << input_channels << '\n';
    std::cout << "Hidden Channels:   " << hidden_channels << '\n';
    std::cout << "Depth:             " << nn_depth << '\n';
    std::cout << "Stem Kernel Size:  " << stem_kernel_size << '\n';
    std::cout << "Conv1 Kernel Size: " << conv1_size << '\n';
    std::cout << "Conv2 Kernel Size: " << conv2_size << '\n';
    std::cout << "Conv3 Kernel Size: " << conv3_size << '\n';
    std::cout << "Conv Bias:         " << std::boolalpha << conv_bias_on << '\n';
    std::cout << "DType:             " << static_cast<int>(dtype) << '\n';
    std::cout << "Section Count:     " << section_count << '\n';
    std::cout << "Table Offset:      " << table_offset << "\n\n";



    
    constexpr std::array<const char*, 4> section_names = 
    {
        "Stem",
        "Body",
        "Value Head",
        "Policy Head"
    };

    std::cout << "\nSection Table \n";

    for (std::size_t i = 0; i < section_table.size(); ++i)
    {
        std::cout << section_names[i]
                << " | Offset: " << section_table[i].offset
                << " | Size: " << section_table[i].size
                << " bytes\n";
    }

    std::cout << '\n';

    return section_table;
}



std::optional<Network> NetworkFactory(const std::string& input_path)
{
    std::string weight_path = input_path.empty() ? GONN::DEFAULT_WEIGHTS : input_path;

    std::ifstream weights(weight_path, std::ios::binary);

    if (!weights)
    {
        std::cerr << "Failed to open file\n";
        return std::nullopt;;
    }

    const auto section_table = GONN::ProcessNetworkHead(weights);

    if (!section_table)
    {
        return std::nullopt;;
    }

    const auto& sections = section_table.value();

    const auto start = sections[GONN::STEM].offset;
    const auto& last = sections[GONN::POLICY_HEAD];
    
    const auto total_bytes = last.offset + last.size - start;
    
    // when switching to c++20 make for_overwrites
    auto weights_h = std::make_unique<float[]>(total_bytes / sizeof(float));

    weights.seekg(start);
    if (!weights.read(reinterpret_cast<char*>(weights_h.get()), total_bytes))
    {
        return std::nullopt;;
    }

    return std::optional<Network>{std::in_place, sections, weights_h, total_bytes}; 
}
