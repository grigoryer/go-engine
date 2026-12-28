#include "mcts.hpp"
// #include "global.hpp"
#include <algorithm>
#include <cassert>
#include <iomanip>
#include <iostream>

// create a copy of a board. and make the selected move.
// parent is selected we want to explore it a bit more, from there we just make a node of a random move.


MCNode::MCNode(Board& board, MCNode* parent) : board_(board), parent_(parent), parent_move(-1), legal_moves_(board_.GetLegalMoves().size())
{
}


MCNode::MCNode(Board& board, MCNode* parent, int move) : board_(board), parent_(parent), parent_move(move)
{
    board_.MakeMove(move);
    legal_moves_ = board_.GetLegalMoves().size();
}


int MCNode::Rollout()
{
    // rollout, play random moves until terminal.
    // terminal would be reach when two players do pass in a row, so we are gambling.
    // enough rollouts should give us an accurate understanding of the position.
    
    // Make a copy of the board, rollout it and discard it skipping the potentially 150 undos.
    // make a lightweight version of the board, for rollouts without any history updates

    Board rollout_board = board_;

    while (!rollout_board.IsFinished())    
    {
        auto moves = rollout_board.GetLegalMoves();
        int move = moves[move_dist(rnd_gen) % moves.size()];
        rollout_board.MakeMove(move); // random moves
    }

    auto rollout_score = rollout_board.Score(KOMI);
    
    int winner = (rollout_score <= 0 ? (rollout_score == 0 ? 0 : -1) : 1);

    return winner;
}




// if level is fully expanded use the formula UCB to find next node to explore.
// if level is not fully expanded, it expand the next node in line.
MCNode* MCTree::Selection(MCNode* node)
{
    if (node->board_.IsFinished()) { return node; }

    if (node->children_.size() < node->legal_moves_)
    {
        auto moves = node->board_.GetLegalMoves();
        // select a random move (for now switch to policy network later);
        int index = move_dist(rnd_gen) % moves.size();
        
        while (node->moves_to_children_.find(moves[index]) != node->moves_to_children_.end())
        {
            index = (index + 1) % moves.size();
        }


        int move = moves[index];

        auto* new_node = new (next_slot) MCNode(node->board_, node, move);
        next_slot++;

        node->moves_to_children_.insert(move);
        node->children_.push_back(new_node);

        return new_node;
    }

    // actual calculation
    float best_score = std::numeric_limits<float>::lowest();
    MCNode* next_node = nullptr;
    
    // turn to go, if parent is black then the reward should not change, if white it should
    int side_multi = node->board_.turn_to_go_ == Stone::BLACK ? 1 : -1;
    
    for (auto* child : node->children_)
    {
        float exploit = (static_cast<float>(child->score_) * side_multi) / child->visits_;
        float explore = (SEARCH_BIAS * std::sqrt(std::log(node->visits_) / child->visits_));
        float score = exploit + explore;

        //std::cout << exploit << " " << explore << " " << best_score << "\n";
        if (score > best_score)
        {
            best_score = score;
            next_node = child;
        }
    }

    assert(next_node != nullptr);

    return Selection(next_node);
}



void MCTree::Iteration()
{
    // search for the next node to explore
    auto* cur_node = Selection(root);

    // Back prop, update the score and visists.
    int result = cur_node->Rollout();    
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

    next_slot = static_cast<MCNode*>(buffer_ptr_);

    root = new (next_slot) MCNode(main_board_, nullptr);
    next_slot++;
    
    for (int i{}; i < 500; i++)
    {
        Iteration();
        //PrintTree();
        //std::cin.get();
    }

    const int side_change = root->board_.turn_to_go_ == Stone::WHITE ? -1 : 1;
    
    float best_score = std::numeric_limits<float>::min();
    int best_move = PASS_MOVE;

    for (const auto* child : root->children_)
    {
        const float score = child->visits_;
        
        if (score > best_score)
        {
            best_score = score;
            best_move = child->parent_move;
        }
    }

    MCNode* cur_node = static_cast<MCNode*>(buffer_ptr_);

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

            std::cout << "Move " << node->parent_move << RESET;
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
