// At least two of a, b and c are set, or d, e and a are all set.
uint a : 1;
uint b : 1;
uint c : 1;
uint d : 1;
uint e : 1;
require (a == 1 and b == 1) or (a == 1 and c == 1) or (b == 1 and c == 1) or (d == 1 and e == 1 and a == 1);
