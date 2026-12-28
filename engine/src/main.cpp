#include "board.hpp"
#include "global.hpp"
#include "mcts.hpp"
#include <string_view>
#include <iostream>
// #include "inference.cuh"




void SelfPlay(MCTree& mcts);
void PlayAgainstMCTS(MCTree& mcts);



int main(int argc, char* argv[])
{
    MCTree mcts{};

    PlayAgainstMCTS(mcts);
}


void SelfPlay(MCTree& mcts)
{
    int turn = 1;

    while (!mcts.main_board_.IsFinished())
    {
        int move = mcts.Search();
        mcts.main_board_.MakeMove(move);

        std::cout << "Turn " << turn++ << " | Move: " << move << '\n';
        mcts.main_board_.PrintBoard();
        std::cout << '\n';
    }

    std::cout << "Final score: " << mcts.main_board_.Score(KOMI) << '\n';
}


void PlayAgainstMCTS(MCTree& mcts)
{
    constexpr std::string_view columns = "ABCDEFGHJKLMNOPQRST";

    while (!mcts.main_board_.IsFinished())
    {
        mcts.main_board_.PrintBoard();

        std::string input;
        std::cout << "Your move (Black): ";
        if (!(std::cin >> input)) { return; }

        int move = -1;

        if (input == "pass")
        {
            move = PASS_MOVE;
        }
        else if (input.size() == 2)
        {
            auto col = columns.find(input[0]);
            int row = BOARD_SIZE - (input[1] - '0');

            if (col < BOARD_SIZE && row >= 0 && row < BOARD_SIZE)
            {
                move = row * BOARD_SIZE + col;
            }
        }

        if (move == -1 || !mcts.main_board_.MakeMove(move))
        {
            std::cout << "Illegal move\n";
            continue;
        }

        if (mcts.main_board_.IsFinished()) { break; } 

        int response = mcts.Search();
        mcts.main_board_.MakeMove(response);

        if (response == PASS_MOVE)
        {
            std::cout << "White passes\n";
        }
        else
        {
            std::cout << "White plays: " << columns[response % BOARD_SIZE] << BOARD_SIZE - response / BOARD_SIZE << '\n';
        }
    }

    mcts.main_board_.PrintBoard();
    std::cout << "Final score: " << mcts.main_board_.Score(KOMI) << '\n';
}
