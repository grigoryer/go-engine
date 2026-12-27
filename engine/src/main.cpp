#include "board.hpp"
#include "global.hpp"
#include "mcts.hpp"
#include <iostream>
// #include "inference.cuh"

int main(int argc, char* argv[])
{
   MCTree mcts{};

    // for (int i{}; i < 30; i++)    
    // {
    //     auto moves = mcts.main_board_.GetLegalMoves();
    //     int move = moves[move_dist(rnd_gen) % moves.size()];
    //     mcts.main_board_.MakeMove(move); // random moves
    // }

    while (!mcts.main_board_.IsFinished())
    {
        int move = mcts.Search();
        if (move == -1)
        {
            break;
        }
        mcts.main_board_.MakeMove(move);
        std::cout << move << "\n";
        mcts.main_board_.PrintBoard();
    }

    std::cout << mcts.main_board_.Score(KOMI);
}
