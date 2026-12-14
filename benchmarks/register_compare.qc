// Two 3-bit numbers: x below y, y at most 5, x not zero.
uint x : 3;
uint y : 3;
require x < y;
require y <= 5;
require x != 0;
