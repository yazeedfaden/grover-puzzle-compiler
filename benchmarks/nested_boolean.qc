// Nested or, and and not over six bits.
uint a : 1;
uint b : 1;
uint c : 1;
uint d : 1;
uint e : 1;
uint f : 1;
require not ((a == 1 and b == 1) or (c == 1 and d == 1)) and (e == 1 or f == 1 or a != d);
