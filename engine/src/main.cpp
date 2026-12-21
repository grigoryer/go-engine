#include "board.hpp"
#include "global.hpp"

int main()
{
    Board board;

    board.MakeMove(0);
    board.MakeMove(80);

    board.MakeMove(1);
    board.MakeMove(79);

    board.MakeMove(2);
    board.MakeMove(78);

    board.MakeMove(2 + BOARD_SIZE * 1);
    board.MakeMove(77);
    board.MakeMove(2 + BOARD_SIZE * 2);
    board.MakeMove(76);
    board.MakeMove(0 + BOARD_SIZE * 2);
    board.MakeMove(75);
    board.MakeMove(1 + BOARD_SIZE * 2);
    board.MakeMove(74);
    board.MakeMove(0 + BOARD_SIZE * 1);

    board.PrintBoard();
    auto moves = board.GetLegalMoves();

    board.PrintBoard();
    
    PrintLegalMoves(moves);

    board.PrintBoard();

    return 0;
}
