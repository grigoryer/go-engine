#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <istream>
#include <optional>
#include <string>


namespace GONN
{
    inline const std::string DEFAULT_WEIGHTS = ""; // DEFAULT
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

    enum SectionTypes : uint8_t
    {
        STEM,
        BODY,
        VALUE_HEAD,
        POLICY_HEAD
    };


    [[nodiscard]] std::optional<GONN::SectionTable> ProcessNetworkHead(std::ifstream& weights);


    template<typename T>
    bool ReadBinary(std::istream& stream, T& value)
    {
        return static_cast<bool>(stream.read(reinterpret_cast<char*>(&value), sizeof(T)));
    }


}

