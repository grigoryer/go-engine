#include "board.hpp"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <algorithm>


Board::Board()
{
    occupancy_.ClearBoard();
    groups_.fill(-1);
    liberties_.fill(-1);
    history_.push_back({occupancy_, ko_point_, turn_to_go_, pass_, game_finished_});
}

bool Board::IsSolo(int idx, Stone stone)
{
    bool solo = true;

    ForEachNeighbor(idx, [this, stone, &solo](int index)
    {
        if (occupancy_[stone][index])
        {
            solo = false;
        }
    });

    return solo;
}

// returns neighbor group id of new group or -1 if no neighbors
NeighborGroups Board::GetNeighborIds(int idx, Stone stone)
{
    NeighborGroups result;

    // find which groups are neighbors and the smallest id of them
    ForEachNeighbor(idx, [this, stone, &result](int index)
    {
        const int id = groups_[index];

        if (id == -1)
        {
            return;
        }

        for (const auto& entry : result.ids)
        {
            if (entry.first == id)
            {
                return;
            }
        }
        
        result.ids[result.count++] = {id, index};

        if (occupancy_[stone][index] && (result.min_id == -1 || id < result.min_id))
        {
            result.min_id = id;
        }
        
    });

    return result;
}

void Board::ReleaseMergedGroups(const NeighborGroups& neighbors, Stone stone)
{
    if (neighbors.count != 0)
    {
        // since all of the ids will be joined except smallest.
        // Clear them from the list.
        for (const auto& [n_id, n_idx] : neighbors.ids)
        {
            if (n_id != -1 && n_id != neighbors.min_id && occupancy_[stone][n_idx])
            {
                liberties_[n_id] = -1;
                latest_group_ = std::min(latest_group_, static_cast<int>(n_id));
            }
        }
    }
}

int Board::CreateGroup(int idx, int liberties_count)
{
    int group_id = latest_group_;
    liberties_[group_id] = liberties_count;

    while (latest_group_ < liberties_.size() && liberties_[latest_group_] != -1)
    {
        ++latest_group_;
    }

    groups_[idx] = group_id;
    liberties_[group_id] = liberties_count;

    return group_id;
}

int Board::MergeGroups(int idx, int neighbor_id, Stone stone)
{
    int group_id = neighbor_id;

    groups_[idx] = group_id;
    liberties_[group_id] = 0;

    seen_ = 0;
    RedoGroupLiberties(idx, group_id, stone);

    return group_id;
}

int Board::AdjustLiberties(int idx, const NeighborGroups& neighbors)
{
    int own_count{};

    ForEachNeighbor(idx, [this, &own_count](int index)
    {
        if (groups_[index] == -1)
        {
            ++own_count;
        }
    });

    for (int i = 0; i < neighbors.count; ++i)
    {
        --liberties_[neighbors.ids[i].first];
    }

    return own_count;
}

void Board::RedoGroupLiberties(int idx, int group_id, Stone stone)
{
    ForEachNeighbor(idx, [this, group_id, stone](int neighbor_idx)
    {
        if (seen_[neighbor_idx])
        {
            return;
        }

        seen_[neighbor_idx] = true;

        if (occupancy_.IsSlotEmpty(neighbor_idx))
        {
            ++liberties_[group_id];
        }
        else if (occupancy_[stone][neighbor_idx])
        {
            groups_[neighbor_idx] = group_id;
            RedoGroupLiberties(neighbor_idx, group_id, stone);
        }
    });
}

void Board::RemoveGroup(int idx, int group_id)
{
    review_groups_.clear();
    groups_[idx] = -1;
    occupancy_.RemoveStone(idx);

    RemoveGroupRecurse(idx, group_id);

    liberties_[group_id] = -1;
    latest_group_ = std::min(latest_group_, group_id);

    for (const auto& [review_group_id, review_idx] : review_groups_)
    {
        liberties_[review_group_id] = 0;
        seen_.reset();
        seen_.set(review_idx);
        RedoGroupLiberties(review_idx, review_group_id,occupancy_.GetStone(review_idx) );
    }
}

void Board::RemoveGroupRecurse(int idx, int group_id)
{
    ForEachNeighbor(idx, [this, group_id](int neighboor_idx)
    {
        if (groups_[neighboor_idx] == group_id)
        {
            occupancy_.RemoveStone(neighboor_idx);
            groups_[neighboor_idx] = -1;
            RemoveGroupRecurse(neighboor_idx, group_id);
        }
        else if (groups_[neighboor_idx] != -1) // if its another group that means it is the oponent group that needs ot be updateds.
        {
            const auto id = static_cast<int>(groups_[neighboor_idx]);

            for (const auto& group : review_groups_)
            {
                if (group.first == id)
                {
                    return;
                }
            }

            review_groups_.emplace_back(id, neighboor_idx);
        }
    });
}

bool Board::IsLegal(int idx)
{
    assert(idx >= 0 && idx <= PASS_MOVE);

    if (game_finished_) { return false; }
    if (idx == PASS_MOVE) { return true; }
    if (!occupancy_.IsSlotEmpty(idx) || idx == ko_point_)
    {
        return false;
    }

    bool legal_move = false;

    ForEachNeighbor(idx, [this, &legal_move](int neighbor)
    {
        if (legal_move) { return; }

        const Stone stone = occupancy_.GetStone(neighbor);

        if (stone == Stone::NONE)
        {
            legal_move = true;
        }
        else if (stone == turn_to_go_)
        {
            legal_move = liberties_[groups_[neighbor]] >= 2;
        }
        else
        {
            legal_move = liberties_[groups_[neighbor]] == 1;
        }
    });

    return legal_move;
}


bool Board::MakeMove(int row, int col)
{
    auto index{0};
    if (row == -1 || col == -1)
    {
        return false;
    }
    
    if (row == PASS_MOVE || col == PASS_MOVE)
    {
        return MakeMove(PASS_MOVE);
    }
     
    return MakeMove(GetIndex(row, col));
}

bool Board::MakeMove(int idx)
{
    if (!IsLegal(idx))
    {
        return false;
    }

    auto stone = turn_to_go_;

    if (idx == PASS_MOVE) // pass move
    {
        game_finished_ = pass_;
        pass_ = true;
        ko_point_ = -1;

        turn_to_go_ = OppositeStone(stone);
        history_.push_back({occupancy_, ko_point_, stone, pass_, game_finished_});
        return true;
    }
    
    int captured_count{};
    int captured_idx{-1};
    int group_id{};

    auto neighbors = GetNeighborIds(idx, stone);
    int liberties_count = AdjustLiberties(idx, neighbors);
    
    occupancy_.SetStone(turn_to_go_, idx);
    ReleaseMergedGroups(neighbors, stone);

    if (neighbors.min_id == -1) // no neighbors
    {
        group_id = CreateGroup(idx, liberties_count);
    }
    else // Is connected recalculate liberties.
    {
        group_id = MergeGroups(idx, neighbors.min_id, stone);
    }

    // for each neighboor check if there librarties are 0, if yes then remove that group.
    {
        for (const auto& [g_id, n_idx] : neighbors.ids)
        {
            if (g_id != -1 && liberties_[g_id] == 0 && occupancy_[OppositeStone(stone)][n_idx])
            {
                if (IsSolo(n_idx, OppositeStone(stone)))
                {
                    captured_idx = n_idx;
                }

                ++captured_count;
                RemoveGroup(n_idx, g_id);
            }
        }
    }

    if (captured_count == 1 && neighbors.min_id == -1 && liberties_[group_id] == 1 && captured_idx != -1)
    {
        ko_point_ = captured_idx;
    }
    else
    {
        ko_point_ = -1;
    }

    pass_ = false;
    turn_to_go_ = OppositeStone(stone);
    
    history_.push_back({occupancy_, ko_point_, stone, pass_, game_finished_});
    return true;
}

void Board::UndoMove()
{
    if (history_.size() < 2)
    {
        return;
    }

    const bool was_pass = pass_;

    history_.pop_back();
    const auto& previous = history_.back();

    occupancy_ = previous.occupancy_;
    ko_point_ = previous.ko_point_;
    pass_ = previous.pass_;
    game_finished_ = previous.game_finished_;
    turn_to_go_ = history_.size() == 1 ? Stone::BLACK : OppositeStone(previous.turn_);

    // Passing doesn't change groups or liberties
    if (was_pass)
    {
        return;
    }

    groups_.fill(-1);
    liberties_.fill(-1);
    latest_group_ = 0;

    for (int index = 0; index < BOARD_SIZE * BOARD_SIZE; ++index)
    {
        if (occupancy_.IsSlotEmpty(index) || groups_[index] != -1)
        {
            continue;
        }

        const auto group_id = CreateGroup(index, 0);
        seen_.reset();
        seen_.set(index);
        RedoGroupLiberties(index, group_id, occupancy_.GetStone(index));
    }
}

// TODO(grigoryermizin): Add dead stone detection.
float Board::Score(float komi)
{
    int black_area = static_cast<int>(occupancy_[Stone::BLACK].count());
    int white_area = static_cast<int>(occupancy_[Stone::WHITE].count());

    Bitboard visited{};
    std::array<int, BOARD_SIZE * BOARD_SIZE> region{};

    for (int index = 0; index < BOARD_SIZE * BOARD_SIZE; ++index)
    {
        if (visited[index] || !occupancy_.IsSlotEmpty(index))
        {
            continue;
        }

        bool touches_black = false;
        bool touches_white = false;
        int region_size = 1;

        region[0] = index;
        visited.set(index);

        for (int next = 0; next < region_size; ++next)
        {
            ForEachNeighbor(region[next], [&](int neighbor)
            {
                const Stone stone = occupancy_.GetStone(neighbor);

                if (stone == Stone::BLACK)
                {
                    touches_black = true;
                }
                else if (stone == Stone::WHITE)
                {
                    touches_white = true;
                }
                else if (!visited[neighbor])
                {
                    visited.set(neighbor);
                    region[region_size++] = neighbor;
                }
            });
        }

        if (touches_black && !touches_white)
        {
            black_area += region_size;
        }
        else if (touches_white && !touches_black)
        {
            white_area += region_size;
        }
    }

    return black_area - white_area - komi;
}

bool Board::IsFinished() const
{
    return game_finished_;
}

MoveMask Board::GetLegalMoves()
{
    if (game_finished_){ return {}; }

    // non occupied intersections
    Bitboard empty = ~(occupancy_[Stone::BLACK] | occupancy_[Stone::WHITE]);

    // checks empty north west south east, any node here that is empty has atleast one free location.
    const Bitboard adjacent = (empty >> BOARD_SIZE) | (empty << BOARD_SIZE) | ((empty & ~LEFT_EDGE) >> 1) | ((empty & ~RIGHT_EDGE) << 1);
    
    MoveMask moves;
    
    for (int i{}; i < BOARD_AREA; ++i)
    {
        // short circuit if its occupied.
        // short circuit if its adjcent, if not double check it could be capture, or surronded by allies.
        if (empty[i] && (adjacent[i] || IsLegal(i))) 
        {
            moves.set(i);
        }
    }

    moves.set(PASS_MOVE);
    return moves;
}


void Board::PackBoard(float* output)
{
    occupancy_.PackOccupancy(turn_to_go_, output);
    std::fill(output + (BOARD_AREA * 2), output + (BOARD_AREA * 3), turn_to_go_ == Stone::BLACK ? 1.0f : 0.0f);
}
















void Board::PrintGroups() const
{
    std::cout << "Group Ids\n";
    for (int row{}; row < BOARD_SIZE; ++row)
    {
        for (int col{}; col < BOARD_SIZE; ++col)
        {
            int group = groups_[GetIndex(row, col)];

            if (group != -1)
            {
                std::cout << group;
            }
            else
            {
                std::cout << ".";
            }

            std::cout << " ";
        }

        std::cout << "\n";
    }

    std::cout << "\n";
}

void Board::PrintLiberties() const
{
    std::cout << "Liberties\n";
    for (int row{}; row < BOARD_SIZE; ++row)
    {
        for (int col{}; col < BOARD_SIZE; ++col)
        {
            auto group_id = groups_[GetIndex(row, col)];
            auto liberties = group_id == -1 ? -1 : liberties_[group_id];

            if (liberties != -1)
            {
                std::cout << liberties;
            }
            else
            {
                std::cout << ".";
            }

            std::cout << " ";
        }

        std::cout << "\n";
    }

    std::cout << "\n";
}

void Board::PrintBoard() const
{
    constexpr char columns[] = "ABCDEFGHJKLMNOPQRST";

    for (int row = 0; row < BOARD_SIZE; ++row)
    {
        std::cout << std::setw(2) << BOARD_SIZE - row << " | ";

        for (int col = 0; col < BOARD_SIZE; ++col)
        {
            const Stone stone = occupancy_.GetStone(GetIndex(row, col));

            std::cout << (stone == Stone::BLACK ? 'X' :
                          stone == Stone::WHITE ? 'O' : '.') << ' ';
        }

        std::cout << '\n';
    }

    std::cout << "   +";
    for (int col = 0; col < BOARD_SIZE; ++col)
    {
        std::cout << "--";
    }

    std::cout << "\n     ";
    for (int col = 0; col < BOARD_SIZE; ++col)
    {
        std::cout << columns[col] << ' ';
    }

    std::cout << '\n';
}


void PrintLegalMoves(std::vector<int>& moves)
{
    for (int i{}; i < BOARD_SIZE; i++)
    {
        for (int j{}; j < BOARD_SIZE; j++)
        {
            int id = i * BOARD_SIZE + j;
            char ch = '.';

            if (std::find(moves.begin(), moves.end(), id) != moves.end())
            {
                ch = 'x';
            }

            std::cout << ch << " ";
           
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}
