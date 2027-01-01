#include "board.hpp"
#include "global.hpp"
#include "mcts.hpp"
#include <string_view>
#include <iostream>
#include <charconv>
#include <cctype>
#include <string>
// #include "inference.cuh"


void SelfPlay(MCTree& mcts);
void HumanPlay(MCTree& mcts);


int main(int argc, char* argv[])
{
    MCTree mcts{};

    HumanPlay(mcts);
}


constexpr std::string_view COLUMNS = "ABCDEFGHJKLMNOPQRST";

std::string FormatMove(int move)
{
    if (move == PASS_MOVE)
    {
        return "pass";
    }

    return std::string(1, COLUMNS[move % BOARD_SIZE]) + std::to_string(BOARD_SIZE - move / BOARD_SIZE);
}

void SelfPlay(MCTree& mcts)
{
    int turn = 1;

    while (!mcts.IsFinished())
    {
        const int move = mcts.Search();

        if (!mcts.MakeMove(move))
        {
            std::cerr << "Engine generated an illegal move\n";
            return;
        }

        std::cout << "Turn " << turn++
                  << " | Move: " << FormatMove(move) << '\n';

        mcts.PrintBoard();
        std::cout << '\n';
    }

    std::cout << "Final score: " << mcts.Score() << '\n';
}


void HumanPlay(MCTree& mcts)
{
    while (!mcts.IsFinished())
    {
        mcts.PrintBoard();

        std::string input;
        std::cout << "Your move (Black): ";

        if (!(std::cin >> input)) { return; }

        int move = -1;

        if (input == "pass")
        {
            move = PASS_MOVE;
        }
        else if (input.size() >= 2 && input.size() <= 3)
        {
            const auto col = COLUMNS.find(
                std::toupper(static_cast<unsigned char>(input[0]))
            );

            int number{};
            const auto* begin = input.data() + 1;
            const auto* end = input.data() + input.size();

            auto [ptr, ec] = std::from_chars(begin, end, number);

            if (ec == std::errc{} && ptr == end &&
                col < BOARD_SIZE && number >= 1 && number <= BOARD_SIZE)
            {
                move = (BOARD_SIZE - number) * BOARD_SIZE + col;
            }
        }

        if (move == -1 || !mcts.MakeMove(move))
        {
            std::cout << "Illegal move\n";
            continue;
        }

        if (mcts.IsFinished()) { break; }

        const int response = mcts.Search();

        if (!mcts.MakeMove(response))
        {
            std::cerr << "Engine generated an illegal move\n";
            return;
        }

        std::cout << "White plays: " << FormatMove(response) << '\n';
    }

    mcts.PrintBoard();
    std::cout << "Final score: " << mcts.Score() << '\n';
}
