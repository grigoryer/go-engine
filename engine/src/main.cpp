#include "board.hpp"
#include "global.hpp"
#include "inference.cuh"

int main(int argc, char* argv[])
{
    float position[BATCH_SIZE * INPUT_CHANNELS * BOARD_SIZE * BOARD_SIZE] =
    {
        // Own stones (Black)
        0,0,0,0,0,0,0,0,0,
        0,0,1,0,0,0,0,0,0,
        0,1,1,0,0,0,0,1,0,
        0,0,1,0,1,1,0,1,0,
        0,0,0,1,0,0,1,0,0,
        0,0,0,1,1,0,1,1,0,
        0,1,0,0,0,1,0,0,0,
        0,0,1,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,

        // Opponent stones (White)
        0,0,0,0,0,0,0,0,0,
        0,0,0,1,0,0,1,0,0,
        0,0,0,1,0,1,1,0,0,
        0,1,0,0,0,0,1,0,0,
        0,1,1,0,0,1,0,0,0,
        0,0,1,0,0,1,0,0,0,
        0,0,0,1,1,0,0,1,0,
        0,0,0,0,0,0,1,0,0,
        0,0,0,0,0,0,0,0,0,

        // Black to move
        1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,
    };

    std::string weight_path = "";
    
    if (argc > 1)
    {
        weight_path = argv[1];
    }

    auto network = NetworkFactory(weight_path);

    if (!network)
    {
        return 1;
    }

    network->Forward(position);

    network->PrintLatestForward();

    return 0;

}
