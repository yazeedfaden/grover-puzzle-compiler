// Doubling a and b: 2a == 2b modulo 8 with a and b different.
uint a : 3; uint b : 3;
require a + a == b + b;
require a != b;
require a < 6;
