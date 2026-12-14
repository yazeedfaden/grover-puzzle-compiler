// Two 4-bit sums compared with each other, and a sum that must avoid 3.
uint a : 4;
uint b : 4;
require a + 5 == b + 2;
require a + b != 3;
