#include "inference.cuh"
#include <iostream>
#include <iomanip>
#include "global.hpp"


void Network::PrintLatestForward()
{
    constexpr char columns[] = "ABCDEFGHJKLMNOPQRST";

    std::cout << std::fixed << std::setprecision(4)
              << "Value: " << value_output_[0] << "\n\n";

    for (int row = 0; row < BOARD_SIZE; ++row)
    {
        std::cout << std::setw(2) << BOARD_SIZE - row << " |";

        for (int col = 0; col < BOARD_SIZE; ++col)
        {
            int idx = row * BOARD_SIZE + col;

            std::cout << std::fixed << std::setprecision(0)
                      << std::setw(4) << policy_output_[idx] * 100;
        }

        std::cout << '\n';
    }

    std::cout << "   |";

    for (int col = 0; col < BOARD_SIZE; ++col)
    {
        std::cout << " ___";
    }

    std::cout << "\n    ";

    for (int col = 0; col < BOARD_SIZE; ++col)
    {
        std::cout << std::setw(4) << columns[col];
    }

    std::cout << "\n\nPass: " << std::fixed << std::setprecision(2)
              << policy_output_[BOARD_SIZE * BOARD_SIZE] * 100
              << "%\n";
}
