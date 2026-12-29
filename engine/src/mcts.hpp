#pragma once

#include "board.hpp"
#include <bitset>
#include <random>

constexpr float SEARCH_BIAS = 1.414;
constexpr int NODES_SEARCH = 10000;

// for now lets do 10 million nodes.
constexpr size_t BUFFER_SIZE = 64 * (NODES_SEARCH + 1);


static std::mt19937 rnd_gen{};
static std::uniform_int_distribution<int> move_dist{0, BOARD_AREA};


class MCNode
{
public:
    std::vector<MCNode*> children_;
    MoveMask unexpanded_moves_;
    MCNode* parent_{nullptr};
    float score_{}; // abosulte, negative = white, positive = black.
    uint32_t visits_{};
    int16_t parent_move_{}; // index that parent took to get here.

    MCNode(MCNode* parent, MoveMask possible_moves, int move);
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
    float Rollout();
    
    void Iteration();
    Board working_board_;
    
public:
    Board main_board_;


    int Search();

    MCTree() : buffer_ptr_(malloc(BUFFER_SIZE)), next_slot(static_cast<MCNode*>(buffer_ptr_)) { }
    MCTree(MCTree& other) = delete;
    MCTree(MCTree&& other) = default;
    ~MCTree() { free(buffer_ptr_); }

    void PrintTree(int max_depth = 3, int min_visits = 1);
};









