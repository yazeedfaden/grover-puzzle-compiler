// A sum that is 0 or a register that is not 2, and a and c different.
uint a : 2; uint b : 2; uint c : 2;
require (a + b == 0 or c != 2) and not (a == c);
