#pragma once

#include <random>
#include "board.hpp"
#include "inference.cuh"

constexpr float SEARCH_BIAS = 1.414;
constexpr int NODES_SEARCH = 30000;

// for now lets do 10 million nodes.

static std::mt19937 rnd_gen{};
static std::uniform_int_distribution<int> move_dist{0, BOARD_AREA};


class MCNode
{
public:
    std::vector<MCNode*> children_;
    MCNode* parent_{nullptr};
    float prior_{};
    float score_{}; // abosultie, negative = white, positive = black.
    uint32_t visits_{};
    uint32_t virtual_visits_{};
    int16_t parent_move_{}; // index that parent took to get here.
    bool pending_inference_{false};

    MCNode(MCNode* parent, float policy_score, int move);
};

struct FreeNode
{
    FreeNode* next_free_{nullptr};
};

static_assert(sizeof(FreeNode) <= sizeof(MCNode), "Invalid Freenode size");


constexpr size_t NODE_CAPACITY = 30'000'000;
constexpr size_t BUFFER_SIZE = sizeof(MCNode) * NODE_CAPACITY;

// Tree, handles the
// 1. Selection, 2. Expansion, and 4. Backprop
// 3. simulation is inside hte MCNode::Rollout();

// Since this tree can blowup in size, we will create a heap block, and manage it from there.
class MCTree
{
    Network go_nn_;

    std::vector<MCNode*> batched_nodes_;
    std::vector<bool> black_to_go_;

    float* batch_ptr_{nullptr};
    float* next_board_{nullptr};
    FreeNode free_list_{nullptr};

    void* buffer_ptr_{nullptr};
    MCNode* next_node_{};
    MCNode* root_{};
    
    Board main_board_;
    Board working_board_;

    MCNode* Selection(MCNode* node);
    float Rollout();    
    void Iteration();

    void AddBoard(); // helpers, manage pointers of the batches.
    void RunForward();
    void ScoreChildren(const int board_id);

    MCNode* AllocateNode(MCNode* parent, float policy_score, int move);
    void RecycleNode(MCNode* node);

public:

    MCTree() : 
        go_nn_(NetworkFactory("").value()),  // change this to weight path.
        batch_ptr_(static_cast<float*>(malloc(BATCH_SIZE * INPUT_CHANNELS * BOARD_AREA * sizeof(float)))),
        next_board_(batch_ptr_),
        buffer_ptr_(malloc(BUFFER_SIZE)), 
        next_node_(static_cast<MCNode*>(buffer_ptr_)),
        root_(AllocateNode(nullptr, 1.0F, -1)) // must be after all the other pointers are allocated.
    { }

    MCTree(MCTree& other) = delete;
    MCTree(MCTree&& other) = delete;

    ~MCTree()
    {
        if (root_)
        {
            RecycleNode(root_);
        }

        free(batch_ptr_);
        free(buffer_ptr_);
    }

    int Search();
    bool MakeMove(int move);


    bool IsFinished() { return main_board_.IsFinished(); }
    void PrintBoard() { main_board_.PrintBoard(); }
    float Score() { return main_board_.Score(KOMI); }


    void PrintTree(int max_depth = 3, int min_visits = 1);
};









