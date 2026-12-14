// 4-bit registers compared with an offset of 3.
uint x : 4;
uint y : 4;
require x + 3 < y;
require y != x + 3;
