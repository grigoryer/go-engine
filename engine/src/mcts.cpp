#include "mcts.hpp"
// #include "global.hpp"
#include <algorithm>
#include <cassert>
#include <iomanip>
#include <iostream>

// Both nodes, have to be created AFTER the board is already in that state.
MCNode::MCNode(MCNode* parent, float policy_score, int move = -1) : parent_(parent), prior_(policy_score), parent_move_(move)
{ }

int RandomMove(const MoveMask& moves)
{
    assert(moves.any());

    int idx = move_dist(rnd_gen);

    while (!moves[idx])
    {
        idx = move_dist(rnd_gen);
    }

    return idx;
}


float MCTree::Rollout()
{
    // rollout, play random moves until terminal.
    // terminal would be reach when two players do pass in a row, so we are gambling.
    // enough rollouts should give us an accurate understanding of the position.
    
    // Make a copy of the board, rollout it and discard it skipping the potentially 150 undos.
    // make a lightweight version of the board, for rollouts without any history updates
    
    // old implementation
    // while (!working_board_.IsFinished())    
    // {
    //     const auto moves = working_board_.GetLegalMoves();
    //     const int move = RandomMove(moves);

    //     working_board_.MakeMove(move); // random moves
    // }

    // auto rollout_score = working_board_.Score(KOMI);
    // float winner = (rollout_score <= 0 ? (rollout_score == 0 ? 0.0F : -1.0F) : 1.0F);

    if (working_board_.IsFinished()) 
    { 
        auto rollout_score = working_board_.Score(KOMI);
        return (rollout_score <= 0 ? (rollout_score == 0 ? 0.0F : -1.0F) : 1.0F);
    }

    return go_nn_.value_output_[0] * (working_board_.turn_to_go_ == Stone::BLACK ? 1 : -1);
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
    // terminal node we can just return early.
    if (working_board_.IsFinished()) { return node; }

    // node is unexplored, pass is always available so empty children means unexplored.
    if (node->children_.empty())
    {
        AddBoard();
        RunForward();
        // generate legal moves.
        MoveMask legal_moves = working_board_.GetLegalMoves();
        node->children_.reserve(legal_moves.count());

        float* policy_output_ = go_nn_.policy_output_.data();
        float denom{0.0F};

        for (int move{}; move <= BOARD_AREA; move++)
        {
            if (!legal_moves[move]) { continue; }

            denom += policy_output_[move];

            node->children_.push_back(AllocateNode(node, policy_output_[move], move));
        }
        
        if (denom != 0.0F)
        {
            for (auto* child : node->children_)
            {
                child->prior_ /= denom;
            }
        }
        else // should be uncommon, if our network is terrible.
        {
            float score = 1.0F / node->children_.size();
            for (auto* child : node->children_)
            {
                child->prior_ = score;
            }
        }

        return node;
    }

    // select new node for exploration.

    // actual calculation
    float best_score = std::numeric_limits<float>::lowest();
    MCNode* next_node = nullptr;
    
    // turn to go, if parent is black then the reward should not change, if white it should
    const int side_multi = working_board_.turn_to_go_ == Stone::BLACK ? 1 : -1;
    const float parent_visits = std::sqrt(node->visits_);

    for (auto* child : node->children_)
    {
        float exploit = child->visits_  ? (child->score_ * side_multi) / child->visits_ : 0.0F;

        // added PUCT, using policy netowrk as a exploration score.
        float explore = (SEARCH_BIAS * child->prior_ * (parent_visits / (1 + child->visits_)));
        float score = exploit + explore;

        // std::cout << exploit << " " << explore << " " << best_score << "\n";
        if (score > best_score)
        {
            best_score = score;
            next_node = child;
        }
    }

    assert(next_node != nullptr);
    working_board_.MakeMove(next_node->parent_move_);

    return Selection(next_node);
} 



void MCTree::Iteration()
{
    working_board_ = main_board_;
    // search for the next node to explore
    auto* cur_node = Selection(root_);

    // Back prop, update the score and visists.
    float result = Rollout(); // rolls out the position working_board_ is currently at.
    
    while (cur_node != nullptr)
    {
        cur_node->visits_ += 1;
        cur_node->score_ += result;
        cur_node = cur_node->parent_;
    }
}


int MCTree::Search()
{
    if (main_board_.IsFinished()) { return -1; }
    
    working_board_ = main_board_;
    
    for (int i{}; i < NODES_SEARCH; i++)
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
