// Three 3-bit numbers that add up to 6, with a at most b.
uint a : 3; uint b : 3; uint c : 3;
require (a + b) + c == 6;
require a <= b;
