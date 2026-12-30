#pragma once

#include <bitset>

constexpr int NN_DEPTH = 32;
constexpr int STEM_KERNEL_SIZE = 5;
constexpr int KERNEL_SIZE = 3;
constexpr int CHANNEL_COUNT = 16;
constexpr int INPUT_CHANNELS = 3;
constexpr int BOARD_SIZE = 9;
constexpr int BOARD_AREA = BOARD_SIZE * BOARD_SIZE;
constexpr int BATCH_SIZE = 1;
constexpr int TILE_SIZE = 4;
constexpr int COARSE_FACTOR = 4;
constexpr float TEMP = 0.95;


using MoveMask = std::bitset<BOARD_AREA + 1>;
using Bitboard = std::bitset<BOARD_AREA>;


inline const Bitboard LEFT_EDGE = []
{
    Bitboard edge;

    for (int row = 0; row < BOARD_SIZE; ++row)
    {
        edge.set(row * BOARD_SIZE);
    }

    return edge;
}();

inline const Bitboard RIGHT_EDGE = LEFT_EDGE << (BOARD_SIZE - 1);
