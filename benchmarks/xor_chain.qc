// Pairs of bits that must differ, plus one more condition.
uint a : 1;
uint b : 1;
uint c : 1;
uint d : 1;
uint e : 1;
require a != b and c != d and (e == 1 or a == c);
