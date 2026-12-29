#include "mcts.hpp"
// #include "global.hpp"
#include <algorithm>
#include <cassert>
#include <iomanip>
#include <iostream>


// Both nodes, have to be created AFTER the board is already in that state.
MCNode::MCNode(MCNode* parent, uint16_t move_count) : parent_(parent), parent_move_(-1), move_count_(move_count)
{ }

MCNode::MCNode(MCNode* parent, int move, uint16_t move_count) : parent_(parent), parent_move_(move), move_count_(move_count)
{ }


int MCTree::Rollout()
{
    // rollout, play random moves until terminal.
    // terminal would be reach when two players do pass in a row, so we are gambling.
    // enough rollouts should give us an accurate understanding of the position.
    
    // Make a copy of the board, rollout it and discard it skipping the potentially 150 undos.
    // make a lightweight version of the board, for rollouts without any history updates
    while (!working_board_.IsFinished())    
    {
        auto moves = working_board_.GetLegalMoves();
        int move = moves[move_dist(rnd_gen) % moves.size()];
        working_board_.MakeMove(move); // random moves
    }

    auto rollout_score = working_board_.Score(KOMI);
    
    float winner = (rollout_score <= 0 ? (rollout_score == 0 ? 0 : -1) : 1);

    return winner;
}




// if level is fully expanded use the formula UCB to find next node to explore.
// if level is not fully expanded, it expand the next node in line.

// reutrns last node at seen before rollout for backpro.
// working board should be at the rollout node when this ends.
MCNode* MCTree::Selection(MCNode* node)
{
    if (working_board_.IsFinished()) { return node; }

    if (node->children_.size() < node->move_count_)
    {
        auto moves = working_board_.GetLegalMoves();
        // select a random move (for now switch to policy network later);
        size_t index = move_dist(rnd_gen) % moves.size();
        
        // bitset for the used children.
        while (node->used_moves_.test(moves[index])) // returns true on used.
        {
            index = (index + 1) % node->move_count_;
        }

        // working board moves BEFORE it creates node.
        working_board_.MakeMove(moves[index]);
        auto* new_node = new (next_slot) MCNode(node, moves[index], working_board_.GetLegalMoves().size());

        next_slot++;

        node->used_moves_.set(moves[index]);
        node->children_.emplace_back(new_node);

        return new_node;
    }

    // actual calculation
    float best_score = std::numeric_limits<float>::lowest();
    MCNode* next_node = nullptr;
    
    // turn to go, if parent is black then the reward should not change, if white it should
    const int side_multi = working_board_.turn_to_go_ == Stone::BLACK ? 1 : -1;
    
    for (auto* child : node->children_)
    {
        float exploit = (static_cast<float>(child->score_) * side_multi) / child->visits_;
        float explore = (SEARCH_BIAS * std::sqrt(std::log(node->visits_) / child->visits_));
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
    auto* cur_node = Selection(root);

    // Back prop, update the score and visists.
    int result = Rollout(); // rolls out the position working_board_ is currently at.
    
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

    next_slot = static_cast<MCNode*>(buffer_ptr_);
    root = new (next_slot) MCNode(nullptr, working_board_.GetLegalMoves().size());
    
    next_slot++;
    
    for (int i{}; i < NODES_SEARCH; i++)
    {
        Iteration();
    }
    
    float best_score = std::numeric_limits<float>::min();
    int best_move = PASS_MOVE;

    for (const auto* child : root->children_)
    {
        const float score = child->visits_;
        
        if (score > best_score)
        {
            best_score = score;
            best_move = child->parent_move_;
        }
    }

    auto* cur_node = static_cast<MCNode*>(buffer_ptr_);

    while (cur_node < next_slot)
    {
        cur_node->~MCNode();
        cur_node++;
    }

    root = nullptr;

    return best_move;
}


void MCTree::PrintTree(int max_depth, int min_visits)
{
    if (!root)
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

    print(print, root, "", true, 0, false);
}
