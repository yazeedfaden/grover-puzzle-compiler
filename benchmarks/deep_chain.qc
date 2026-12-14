// A sum of three registers and a constant, and a comparison of two sums.
uint x : 2;
uint y : 2;
uint z : 2;
require x + y + z + 1 == 0;
require x + y < z + 2;
