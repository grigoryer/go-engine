#pragma once

#include <bitset>
#include <random>

#include "board.hpp"
#include "inference.cuh"
#include "loader.hpp"

constexpr float SEARCH_BIAS = 1.414;
constexpr int NODES_SEARCH = 10000;

// for now lets do 10 million nodes.
constexpr size_t BUFFER_SIZE = 64 * (NODES_SEARCH + 1) * 82;

static std::mt19937 rnd_gen{};
static std::uniform_int_distribution<int> move_dist{0, BOARD_AREA};


class MCNode
{
public:
    std::vector<MCNode*> children_;
    MCNode* parent_{nullptr};
    float prior_{};
    float score_{}; // abosulte, negative = white, positive = black.
    uint32_t visits_{};
    int16_t parent_move_{}; // index that parent took to get here.

    MCNode(MCNode* parent, float policy_score, int move);
};



// Tree, handles the
// 1. Selection, 2. Expansion, and 4. Backprop
// 3. simulation is inside hte MCNode::Rollout();

// Since this tree can blowup in size, we will create a heap block, and manage it from there.
class MCTree
{
    Network go_nn_;
    float* batch_ptr_{nullptr};
    float* next_board_{nullptr};

    void* buffer_ptr_{nullptr};
    MCNode* next_node_{};
    MCNode* root_{};
    
    Board working_board_;

    MCNode* Selection(MCNode* node);
    float Rollout();    
    void Iteration();

    void AddBoard(); // helpers, manage pointers of the batches.
    void RunForward();

public:

    Board main_board_;

    MCTree() : 
        go_nn_(NetworkFactory("").value()),  // change this to weight path.
        batch_ptr_(static_cast<float*>(malloc(BATCH_SIZE * INPUT_CHANNELS * BOARD_AREA * sizeof(float)))),
        next_board_(batch_ptr_),
        buffer_ptr_(malloc(BUFFER_SIZE)), 
        next_node_(static_cast<MCNode*>(buffer_ptr_)) 
    { }

    MCTree(MCTree& other) = delete;
    MCTree(MCTree&& other) = delete;

    ~MCTree() 
    { 
        free(batch_ptr_);
        free(buffer_ptr_); 
    }

    int Search();
    void PrintTree(int max_depth = 3, int min_visits = 1);
};









