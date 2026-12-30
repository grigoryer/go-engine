
#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include "global.hpp"
#include <bitset>
#include <cassert>

constexpr int PASS_MOVE = (BOARD_SIZE * BOARD_SIZE);
constexpr float KOMI = 7.0F;


enum class Stone : uint8_t
{
    BLACK,
    WHITE,
    NONE
};

constexpr Stone OppositeStone(Stone stone)
{
    return static_cast<Stone>(static_cast<int>(stone) ^ 1);
};



class Occupancy
{
private:
    std::array<Bitboard, 2> boards_{};

public:
    Bitboard& operator[](Stone stone)
    {
        assert(stone != Stone::NONE);
        return boards_[static_cast<std::size_t>(stone)];
    }

    const Bitboard& operator[](Stone stone) const
    {
        assert(stone != Stone::NONE);
        return boards_[static_cast<std::size_t>(stone)];
    }

    bool IsSlotEmpty(int idx) const
    {
        return !boards_[0][idx] && !boards_[1][idx];
    }

    Stone GetStone(int idx) const
    {
        if (boards_[0][idx]) { return Stone::BLACK; }
        if (boards_[1][idx]) { return Stone::WHITE; }

        return Stone::NONE;
    }

    void RemoveStone(int idx)
    {
        boards_[0].reset(idx);
        boards_[1].reset(idx);
    }

    void SetStone(Stone stone, int idx)
    {
        assert(IsSlotEmpty(idx));
        (*this)[stone].set(idx);
    }

    void ClearBoard()
    {
        boards_[0].reset();
        boards_[1].reset();
    }

    void PackOccupancy(Stone turn_to_go, float* output)
    {
        auto idx = static_cast<std::size_t>(turn_to_go); 
        auto enemy_idx = static_cast<std::size_t>(OppositeStone(turn_to_go));
        
        for (int i{}; i < BOARD_AREA; i++)
        {
            output[i] = boards_[idx][i] ? 1.0F : 0.0F;
            output[i + BOARD_AREA] = boards_[enemy_idx][i] ? 1.0F : 0.0F;
        }
    }
};


struct NeighborGroups
{
    std::array<std::pair<int, int>, 4> ids{{{-1, -1}, {-1, -1}, {-1, -1}, {-1, -1}}};
    int min_id = -1;
    int count = 0;
};


enum class Status : uint8_t
{
    ALIVE,
    DEAD,
    UNKNOWN
};


class Snapshot
{
public:
    Occupancy occupancy_;
    int16_t ko_point_{-1};
    Stone turn_;
    bool pass_{false};
    bool game_finished_{false};
};



class Board
{
private:
    std::vector<Snapshot> history_;
    // board representation
    // ararys for keeping track of groups
    std::array<int16_t, BOARD_SIZE * BOARD_SIZE> groups_; // grid showing each intersection group id. -1 means none.
    std::array<int16_t, BOARD_SIZE * BOARD_SIZE> liberties_; // array at index showing liberties of each group.
    Occupancy occupancy_;

    std::bitset<BOARD_SIZE * BOARD_SIZE> seen_;

    std::vector<std::pair<int, int>> review_groups_; // group id, idx.

    int latest_group_{};
    int16_t ko_point_{-1};


    // game state
    bool pass_ = false;
    bool game_finished_ = false;

    static constexpr int GetIndex(int row, int col)
    {
        return (row * BOARD_SIZE) + col;
    }

    template <typename Func>
    void ForEachNeighbor(int idx, Func func)
    {
        int row = idx / BOARD_SIZE;
        int col = idx % BOARD_SIZE;

        if (row > 0)
        {
            func(idx - BOARD_SIZE);
        }

        if (row + 1 < BOARD_SIZE)
        {
            func(idx + BOARD_SIZE);
        }

        if (col > 0)
        {
            func(idx - 1);
        }

        if (col + 1 < BOARD_SIZE)
        {
            func(idx + 1);
        }
    }

    NeighborGroups GetNeighborIds(int idx, Stone stone);
    bool IsSolo(int idx, Stone stone);

    void ReleaseMergedGroups(const NeighborGroups& neighbors, Stone stone);

    int CreateGroup(int idx, int liberties_count);
    int MergeGroups(int idx, int neighbor_id, Stone stone);

    void RedoGroupLiberties(int idx, int group_id, Stone stone);
    void RemoveGroup(int idx, int group_id);
    void RemoveGroupRecurse(int idx, int group_id);

    int AdjustLiberties(int idx, const NeighborGroups& neighbors);

public:

    Stone turn_to_go_{Stone::BLACK};

    Board();

    bool IsLegal(int idx);
    bool IsFinished() const;
    bool MakeMove(int row, int col);
    bool MakeMove(int idx);
    void UndoMove();
    MoveMask GetLegalMoves(); 
    float Score(float komi);

    void PackBoard(float* output);

    void PrintBoard() const;
    void PrintGroups() const;
    void PrintLiberties() const;
};

void PrintLegalMoves(std::vector<int>& moves);
