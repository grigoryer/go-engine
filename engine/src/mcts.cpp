#include "mcts.hpp"
// #include "global.hpp"
#include <algorithm>
#include <cassert>
#include <iomanip>
#include <iostream>

// Both nodes, have to be created AFTER the board is already in that state.
MCNode::MCNode(MCNode* parent, float policy_score, int move = -1) : parent_(parent), prior_(policy_score), parent_move_(move)
{ }

void HandleSelectMiss(MCNode* node)
{
    while (node != nullptr)
    {
        node->virtual_visits_--;
        node = node->parent_;
    }
}

void Backprop(MCNode* node, float score)
{
    node->pending_inference_ = false;
    
    while (node != nullptr)
    {
        node->virtual_visits_--;
        node->visits_++;
        node->score_ += score;

        node = node->parent_;
    }
}


void MCTree::ScoreChildren(const int board_id)
{
    auto* node = batched_nodes_[board_id];

    const float* policy = go_nn_.policy_output_.data() + board_id * (BOARD_AREA + 1);

    float denom{};

    for (auto* child : node->children_)
    {
        child->prior_ = policy[child->parent_move_];
        denom += child->prior_;
    }

    if (denom != 0.0F)
    {
        for (auto* child : node->children_)
        {
            child->prior_ /= denom;
        }
    }
    else
    {
        const float uniform = 1.0F / node->children_.size();

        for (auto* child : node->children_)
        {
            child->prior_ = uniform;
        }
    }
}



// if level is fully expanded use the formula UCB to find next node to explore.
// if level is not fully expanded, it expand the next node in line.

// new line, if the node is new. and wewant to explore it, we generate ALL the mcnodes at once at 
// store the policy head in them as prior_
// recurse only if we have visisted all the nodes 

// reutrns last node at seen before rollout for backpro.
// working board should be at the rollout node when this ends.
MCNode* MCTree::Selection(MCNode* node)
{
    if (node->pending_inference_)
    {
        HandleSelectMiss(node->parent_);
        return nullptr;
    }

    // terminal node we can just return early.
    node->virtual_visits_++;
    if (working_board_.IsFinished()) { return node; }

    // increase virtual visists, on path

    // node is unexplored leaf node, pass is always available so empty children means unexplored.
    // we will be unrolling this one, so set curretn node to pending.
    if (node->children_.empty())
    {
        const auto moves = working_board_.GetLegalMoves();

        node->children_.reserve(moves.count());

        for (int move{}; move <= BOARD_AREA; move++)
        {
            if (!moves[move]) { continue; }

            node->children_.push_back(AllocateNode(node, 0.0F, move));
        }

        return node;
    }

    // actual calculation
    float best_score = std::numeric_limits<float>::lowest();
    MCNode* next_node = nullptr;
    
    // turn to go, if parent is black then the reward should not change, if white it should
    const int side_multi = working_board_.turn_to_go_ == Stone::BLACK ? 1 : -1;
    const float parent_visits = std::sqrt(node->visits_ + node->virtual_visits_);

    for (auto* child : node->children_)
    {
        if (child->pending_inference_) { continue; } // skip leaf nodes that are already in queue.

        const float visits = child->visits_ + child->virtual_visits_;
        const float exploit = visits > 0 ? (child->score_ * side_multi - child->virtual_visits_) / visits : 0.0F;

        // added PUCT, using policy netowrk as a exploration score.
        float explore = (SEARCH_BIAS * child->prior_ * (parent_visits / (1 + visits)));
        float score = exploit + explore;

        // std::cout << exploit << " " << explore << " " << best_score << "\n";
        if (score > best_score)
        {
            best_score = score;
            next_node = child;
        }
    }

    if (next_node == nullptr) 
    { 
        HandleSelectMiss(node);
        return nullptr; 
    }

    working_board_.MakeMove(next_node->parent_move_);

    return Selection(next_node);
} 



void MCTree::Iteration()
{
    for (int i{}; i < BATCH_SIZE; i++)
    {
        working_board_ = main_board_;
        auto* cur_node = Selection(root_);

        // pat returned null. do inference now.
        if (cur_node == nullptr) { break; }

        if (working_board_.IsFinished())
        {
            const float score = working_board_.Score(KOMI);
            Backprop(cur_node, (score > 0) - (score < 0));
            continue;
        }

        cur_node->pending_inference_ = true;
        AddBoard();
        batched_nodes_.push_back(cur_node);
        black_to_go_.push_back(working_board_.turn_to_go_ == Stone::BLACK);
    }

    if (batched_nodes_.empty()) { return; }

    RunForward();


    for (size_t i{}; i < batched_nodes_.size(); i++)
    {
        const float score = go_nn_.value_output_[i] * (black_to_go_[i] ? 1 : -1);

        ScoreChildren(i);
        Backprop(batched_nodes_[i], score);
    }

    batched_nodes_.clear();
    black_to_go_.clear();
}


int MCTree::Search()
{
    if (main_board_.IsFinished()) { return -1; }
    
    const auto initial_visits = root_->visits_;

    while (root_->visits_ - initial_visits < NODES_SEARCH)
    {
        Iteration();
    }
    
    float best_score = std::numeric_limits<float>::min();
    int best_move = PASS_MOVE;

    for (const auto* child : root_->children_)
    {
        const float score = child->visits_;
        
        if (score > best_score)
        {
            best_score = score;
            best_move = child->parent_move_;
        }
    }

    PrintTree(1, 100);
    return best_move;
}


void MCTree::AddBoard()
{
    working_board_.PackBoard(next_board_);
    next_board_ += INPUT_CHANNELS * BOARD_AREA;
}

void MCTree::RunForward()
{
    go_nn_.Forward(batch_ptr_);
    next_board_ = batch_ptr_;
}

MCNode* MCTree::AllocateNode(MCNode* parent, float policy_score, int move)
{
    // free list is filled just add to the next slot.
    if (free_list_.next_free_ == nullptr)
    {
        if (next_node_ >= static_cast<MCNode*>(buffer_ptr_) + NODE_CAPACITY)
        {
            std::cerr << "NODE BUFFER OVERFLOW\n";
            std::abort();
        }
        
        return (new (next_node_++) MCNode(parent, policy_score, move));
    }

    auto* slot = free_list_.next_free_;
    free_list_.next_free_ = free_list_.next_free_->next_free_; 

    return (new (slot) MCNode(parent, policy_score, move)); 
}

void MCTree::RecycleNode(MCNode* node)
{
    for (auto* child : node->children_)
    {
        RecycleNode(child);
    }

    node->~MCNode();

    free_list_.next_free_ = new (node) FreeNode{free_list_.next_free_};
}

bool MCTree::MakeMove(int move)
{
    if (!main_board_.MakeMove(move))
    {
        return false;
    }

    MCNode* new_root = nullptr;

    for (auto* child : root_->children_)
    {
        if (child->parent_move_ != move)
        {
            RecycleNode(child);
        }
        else 
        {
            new_root = child;
        }
    }
    
    auto* temp = root_;
    root_ = new_root;

    if (root_ != nullptr)
    {
        root_->parent_ = nullptr;
    }

    temp->children_.clear();
    RecycleNode(temp);

    if (root_ == nullptr)
    {
        root_ = AllocateNode(nullptr, 1.0F, -1);
    }

    return true;
};



void MCTree::PrintTree(int max_depth, int min_visits)
{
    if (!root_)
        return;

    std::cout << "Arena consumed: "
    << next_node_ - static_cast<MCNode*>(buffer_ptr_)
    << " / " << NODE_CAPACITY
    << std::endl;

    const char* GREEN  = "\033[32m";
    const char* RED    = "\033[31m";
    const char* YELLOW = "\033[33m";
    const char* RESET  = "\033[0m";

    auto print = [&](auto&& self, MCNode* node,
                     std::string prefix, bool last,
                     int depth, bool best) -> void
    {
        float q = node->visits_
            ? static_cast<float>(node->score_) / node->visits_
            : 0.0f;

        std::cout << prefix;

        if (depth == 0)
            std::cout << "ROOT";
        else
        {
            std::cout << (last ? "└── " : "├── ");

            if (best)
                std::cout << YELLOW;

            std::cout << "Move " << node->parent_move_ << RESET;
        }

        std::cout << " [N=" << node->visits_
                  << ", Q=" << (q > 0 ? GREEN : q < 0 ? RED : RESET)
                  << std::fixed << std::setprecision(3)
                  << q << RESET << "]\n";

        if (depth >= max_depth)
            return;

        std::vector<MCNode*> children;

        for (auto* child : node->children_)
        {
            if (child->visits_ >= min_visits)
                children.push_back(child);
        }

        std::sort(children.begin(), children.end(),
            [](const MCNode* a, const MCNode* b)
            {
                return a->visits_ > b->visits_;
            });

        std::string next_prefix = prefix;

        if (depth > 0)
            next_prefix += last ? "    " : "│   ";

        for (size_t i = 0; i < children.size(); ++i)
        {
            self(self, children[i], next_prefix,
                 i == children.size() - 1,
                 depth + 1, i == 0);
        }
    };

    print(print, root_, "", true, 0, false);
}
