
#include "board.hpp"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <algorithm>

constexpr Stone OppositeStone(Stone stone)
{
    return static_cast<Stone>(static_cast<int>(stone) ^ 1);
};

Board::Board()
{
    grid_.fill(Stone::NONE);
    groups_.fill(-1);
    liberties_.fill(-1);
    history_.push_back({grid_, ko_point_, turn_to_go_, pass_, game_finished_});
}

bool Board::IsSolo(int idx, Stone stone)
{
    int count{};

    ForEachNeighbor(idx, [this, stone, &count](int index)
    {
        if (count > 1) { return; }
        if (stone == grid_[index])
        {
            count++;
        }
    });

    return count == 0;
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

        if (grid_[index] == stone && (result.min_id == -1 || id < result.min_id))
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
            if (n_id != -1 && n_id != neighbors.min_id && grid_[n_idx] == stone)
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

    seen_.fill(false);
    RedoGroupLiberties(idx, group_id, stone);

    return group_id;
}

int Board::AdjustLiberties(int idx)
{
    int own_count{};
    std::array<int, 4> seen_ids{-1, -1, -1, -1};
    int count{};

    ForEachNeighbor(idx, [this, &own_count, &seen_ids, &count](int index)
    {
        if (grid_[index] == Stone::NONE)
        {
            ++own_count;
        }
        else
        {
            int id = groups_[index];

            if (std::find(seen_ids.begin(), seen_ids.end(), id) == seen_ids.end())
            {
                seen_ids[count++] = id;
                --liberties_[id];
            }
        }
    });

    return own_count;
}

void Board::RedoGroupLiberties(int idx, int group_id, Stone stone)
{
    ForEachNeighbor(idx, [this, group_id, stone](int idx)
    {
        if (seen_[idx])
        {
            return;
        }

        seen_[idx] = true;

        if (grid_[idx] == Stone::NONE)
        {
            ++liberties_[group_id];
        }
        else if (grid_[idx] == stone)
        {
            groups_[idx] = group_id;
            RedoGroupLiberties(idx, group_id, stone);
        }
    });
}

void Board::RemoveGroup(int idx, int group_id)
{
    review_groups_.clear();
    groups_[idx] = -1;
    grid_[idx] = Stone::NONE;

    RemoveGroupRecurse(idx, group_id);
    liberties_[group_id] = -1;
    latest_group_ = std::min(latest_group_, group_id);

    for (const auto& [review_group_id, review_idx] : review_groups_)
    {
        liberties_[review_group_id] = 0;
        seen_.fill(false);
        RedoGroupLiberties(review_idx, review_group_id, grid_[review_idx]);
    }
}

void Board::RemoveGroupRecurse(int idx, int group_id)
{
    ForEachNeighbor(idx, [this, group_id](int idx)
    {
        if (groups_[idx] == group_id)
        {
            grid_[idx] = Stone::NONE;
            groups_[idx] = -1;
            RemoveGroupRecurse(idx, group_id);
        }
        else if (groups_[idx] != -1) // if its another group that means it is the oponent group that needs ot be updateds.
        {
            const auto id = static_cast<int>(groups_[idx]);

            for (const auto& group : review_groups_)
            {
                if (group.first == id)
                {
                    return;
                }
            }

            review_groups_.emplace_back(id, idx);
        }
    });
}

bool Board::IsLegal(int idx)
{
    assert(idx >= 0 && idx <= BOARD_SIZE * BOARD_SIZE);

    if (game_finished_) { return false; }
    if (idx == PASS_MOVE) { return true; }
    if ( grid_[idx] != Stone::NONE || idx == ko_point_) {return false; }    

    bool legal_move = false;

    const auto IsFree = [this, &legal_move](int neighbor_id)
    {
        auto stone = grid_[neighbor_id];
        if (stone == Stone::NONE)
        {
            legal_move = true;
            return;
        }
       
        if (stone == turn_to_go_)
        {
            legal_move |= liberties_[groups_[neighbor_id]] >= 2;
        }
        else
        {
            legal_move |= liberties_[groups_[neighbor_id]] == 1;
        }
    };

    ForEachNeighbor(idx, IsFree);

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
        return true;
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
        history_.push_back({grid_, ko_point_, stone, pass_, game_finished_});
        return true;
    }
    
    int captured_count{};
    int captured_idx{-1};
    int group_id{};

    auto neighbors = GetNeighborIds(idx, stone);
    int liberties_count = AdjustLiberties(idx);
    
    grid_[idx] = stone;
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
            if (g_id != -1 && liberties_[g_id] == 0 && grid_[n_idx] == OppositeStone(stone))
            {
                if (IsSolo(n_idx, OppositeStone(stone)))
                {
                    captured_idx = n_idx;
                }

                captured_count++;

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
    
    history_.push_back({grid_, ko_point_, stone, pass_, game_finished_});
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

    grid_ = previous.grid_;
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

    for (int index = 0; index < grid_.size(); ++index)
    {
        if (grid_[index] == Stone::NONE || groups_[index] != -1)
        {
            continue;
        }

        const auto group_id = CreateGroup(index, 0);
        seen_.fill(false);
        seen_[index] = true;
        RedoGroupLiberties(index, group_id, grid_[index]);
    }
}

// TODO(grigoryermizin): Add dead stone detection.
float Board::Score(float komi)
{
    int black_area = 0;
    int white_area = 0;
    std::array<bool, BOARD_SIZE * BOARD_SIZE> visited{};
    std::array<int, BOARD_SIZE * BOARD_SIZE> region{};

    for (int index = 0; index < grid_.size(); ++index)
    {
        if (grid_[index] == Stone::BLACK)
        {
            ++black_area;
        }
        else if (grid_[index] == Stone::WHITE)
        {
            ++white_area;
        }
        else if (!visited[index])
        {
            bool touches_black = false;
            bool touches_white = false;
            int region_size = 1;

            region[0] = index;
            visited[index] = true;

            for (int next = 0; next < region_size; ++next)
            {
                ForEachNeighbor(region[next], [&](int neighbor)
                {
                    const Stone stone = grid_[neighbor];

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
                        visited[neighbor] = true;
                        region[region_size++] = neighbor;
                    }
                });
            }

            if (touches_black && !touches_white)
            {
                black_area += static_cast<int>(region_size);
            }
            else if (touches_white && !touches_black)
            {
                white_area += static_cast<int>(region_size);
            }
        }
    }

    return (black_area - white_area - komi);
}

bool Board::IsFinished() const
{
    return game_finished_;
}

std::vector<int> Board::GetLegalMoves()
{
    if (game_finished_){ return {}; }

    std::vector<int> moves;
    moves.reserve(BOARD_SIZE * (BOARD_SIZE / 2));
    
    for (int i{}; i < BOARD_SIZE * BOARD_SIZE; ++i)
    {
        if (IsLegal(i))
        {
            moves.push_back(i);
        }
    }

    moves.push_back(PASS_MOVE);
    return moves;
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
            Stone stone = grid_[row * BOARD_SIZE + col];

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
