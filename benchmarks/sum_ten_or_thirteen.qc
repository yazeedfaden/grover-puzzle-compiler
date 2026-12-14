// Two 4-bit numbers whose sum is 10 or 13, with a and b different.
uint a : 4; uint b : 4;
require a + b == 10 or a + b == 13;
require a != b;
