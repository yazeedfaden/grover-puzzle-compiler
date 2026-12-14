// Two 4-bit numbers that add up to 3 modulo 16, the first smaller.
uint a : 4;
uint b : 4;
require a + b == 3;
require a < b;
