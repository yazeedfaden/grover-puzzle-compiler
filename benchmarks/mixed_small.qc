// Boolean structure over sums of 2-bit registers.
uint a : 2;
uint b : 2;
uint c : 2;
require (a + b == 3 or b + c == 1) and not (a == c);
