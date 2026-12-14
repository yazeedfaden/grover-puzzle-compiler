// A sum of four registers next to a one-register test.
uint a : 2;
uint b : 2;
uint c : 2;
uint d : 2;
require (a + b) + (c + d) == 2 and d == 1;
