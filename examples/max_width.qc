// Two 4-bit numbers, neither zero, whose sum wraps around to 1: 14 answers out of 256.
uint a : 4;
uint b : 4;
require a + b == 1;
require a != 0;
require b != 0;
