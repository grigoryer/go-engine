#pragma once


#include "board.hpp"
#include <random>
#include <unordered_set>

constexpr float SEARCH_BIAS = 1.414;


// fix later, size of node rn is 920.
// for now lets do 10 million nodes.
constexpr size_t BUFFER_SIZE = 920 * 1e5 + 1;




static std::mt19937 rnd_gen{};
static std::uniform_int_distribution<int> move_dist{0, (BOARD_SIZE * BOARD_SIZE) + 1};


class MCNode
{
public:

    Board board_{};
    std::vector<MCNode*> children_;
    std::unordered_set<int> moves_to_children_;
    MCNode* parent_{nullptr};
    int64_t score_{}; // abosulte, negative = white, positive = black.
    uint32_t visits_{};
    int parent_move{};
    uint16_t legal_moves_{};


    MCNode(Board& board, MCNode* parent);
    MCNode(Board& board, MCNode* parent, int move);

    int Rollout();
};



// Tree, handles the
// 1. Selection, 2. Expansion, and 4. Backprop
// 3. simulation is inside hte MCNode::Rollout();

// Since this tree can blowup in size, we will create a heap block, and manage it from there.
class MCTree
{
    void* buffer_ptr_{nullptr};
    MCNode* next_slot{};
    MCNode* root{};
    
    MCNode* Selection(MCNode* node);
    
    void Iteration();
public:
    Board main_board_;

    int Search();

    MCTree() : buffer_ptr_(malloc(BUFFER_SIZE)), next_slot(static_cast<MCNode*>(buffer_ptr_))
    { }

    MCTree(MCTree& other) = delete;
    MCTree(MCTree&& other) = default;

    ~MCTree()
    {
        free(buffer_ptr_);
    }

    void PrintTree(int max_depth = 3, int min_visits = 1);

};









