#include <fstream>
#include <iostream>
#include <array>
#include "global.hpp"
#include <cstddef>  // std::byte, std::to_integer
#include <iomanip>  // std::hex
#include <string>
#include <cstdint>


std::string DEFAULT_WEIGHTS = ""; // DEFAULT

namespace GONN
{
    inline constexpr std::streamoff HEADER_SIZE = 48;
    inline constexpr std::size_t MAGIC_SIZE = 4;
    inline constexpr std::array<char, MAGIC_SIZE> MAGIC_KEY = {'G', 'O', 'N', 'N'};
    
    struct SectionEntry
    {
        uint64_t offset;
        uint64_t size;
    };

    inline constexpr std::size_t SECTION_COUNT = 4;
    static_assert(sizeof(SectionEntry) == 16);

    using SectionTable = std::array<SectionEntry, SECTION_COUNT>;
}

template<typename T>
bool ReadBinary(std::istream& stream, T& value)
{
    return static_cast<bool>(stream.read(reinterpret_cast<char*>(&value), sizeof(T)));
}


int main(int argc, char* argv[])
{
    std::string weight_path = DEFAULT_WEIGHTS;

    if (argc > 1)
    {
        weight_path = argv[1];
    }

    // load weights
    std::ifstream weights(weight_path, std::ios::binary | std::ios::in);
    if (!weights) 
    {
        std::cerr << "Failed to open file\n";
        return 1;
    }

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
    GONN::SectionTable sections{};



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
        return 1;
    }

    // ERROR CHECKS!
    // magic
    for (size_t i{}; i < GONN::MAGIC_SIZE; i++)
    {
        if (magic[i] != GONN::MAGIC_KEY[i]) 
        {
            std::cerr << "Weights did not match magic";
            return 1;
        }
    }

    read_errors |= uint64_t{nn_board_size != BOARD_SIZE} << 0;
    read_errors |= uint64_t{input_channels != INPUT_CHANNEL} << 1;
    read_errors |= uint64_t{hidden_channels != CHANNEL_COUNT} << 2;
    read_errors |= uint64_t{nn_depth != NN_DEPTH} << 3;
    read_errors |= uint64_t{stem_kernel_size != STEM_KERNEL_SIZE} << 4;
    read_errors |= uint64_t{conv1_size != KERNEL_SIZE} << 5;
    read_errors |= uint64_t{conv2_size != KERNEL_SIZE} << 6;
    read_errors |= uint64_t{conv3_size != 1} << 7;

    if (read_errors)
    {
        std::cerr << "Incompatible network architecture: 0x" << std::hex << read_errors << std::dec << '\n';
        return 1;
    }

    if (conv_bias_on)
    {
        std::cerr << "Convolution bias must be disabled\n";
        return 1;
    }

    // table needs to be at 48, and not inside the header.
    if (table_offset != GONN::HEADER_SIZE)
    {
        std::cerr << "Invalid section table offset\n";
        return 1;
    }

    if (section_count != GONN::SECTION_COUNT)
    {
        std::cerr << "Unexpected section count\n";
        return 1;
    }

    if (!ReadBinary(weights, sections))
    {
        std::cerr << "Failed to read section table\n";
        return 1;
    }


    // Print 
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

    std::cout << "\n=== Section Table ===\n";

    for (std::size_t i = 0; i < sections.size(); ++i)
    {
        std::cout << section_names[i]
                << " | Offset: " << sections[i].offset
                << " | Size: " << sections[i].size
                << " bytes\n";
    }



    std::cout << '\n';
}
