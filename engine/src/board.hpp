
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

static constexpr int GRID_LENGTH = 9;

enum class Stone : uint8_t
{
    BLACK,
    WHITE,
    NONE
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
    std::array<Stone, GRID_LENGTH * GRID_LENGTH> grid_;
    Stone turn_;
};



class Board
{
private:
    std::vector<Snapshot> history_;
    // board representation
    // ararys for keeping track of groups
    std::array<Stone, GRID_LENGTH * GRID_LENGTH> grid_; // showing the occupancy
    std::array<int, GRID_LENGTH * GRID_LENGTH> groups_; // grid showing each intersection group id. -1 means none.
    std::array<int, GRID_LENGTH * GRID_LENGTH> liberties_; // array at index showing liberties of each group.
    std::array<bool, GRID_LENGTH * GRID_LENGTH> seen_{};
    std::vector<std::pair<int, int>> review_groups_; // group id, idx.
    int latest_group_{};

    // scoring variables
    static constexpr float Komi = 7.0F;
    
    // game state
    Stone turn_to_go_{Stone::BLACK};
    bool pass_ = false;
    bool game_finished_ = false;

    static constexpr int GetIndex(int row, int col)
    {
        return (row * GRID_LENGTH) + col;
    }

    template <typename Func>
    void ForEachNeighbor(int idx, Func func)
    {
        int row = idx / GRID_LENGTH;
        int col = idx % GRID_LENGTH;

        if (row > 0)
        {
            func(idx - GRID_LENGTH);
        }

        if (row + 1 < GRID_LENGTH)
        {
            func(idx + GRID_LENGTH);
        }

        if (col > 0)
        {
            func(idx - 1);
        }

        if (col + 1 < GRID_LENGTH)
        {
            func(idx + 1);
        }
    }

    NeighborGroups GetNeighborIds(int idx, Stone stone);
    void ReleaseMergedGroups(const NeighborGroups& neighbors, Stone stone);

    int CreateGroup(int idx, int liberties_count);
    int MergeGroups(int idx, int neighbor_id, Stone stone);

    void RedoGroupLiberties(int idx, int group_id, Stone stone);
    void RemoveGroup(int idx, int group_id);
    void RemoveGroupRecurse(int idx, int group_id);

    int AdjustLiberties(int idx);

    [[nodiscard]] bool IsKo() const;

    
public:

    Board();

    bool IsFinished();
    bool MakeMove(int row, int col);
    bool MakeMove(int idx);
    void UndoMove();
    std::vector<int> GetLegalMoves();
    
    float Score(float komi);
    void PrintBoard();
    void PrintGroups();
    void PrintLiberties();
};

void PrintLegalMoves(std::vector<int>& moves);
