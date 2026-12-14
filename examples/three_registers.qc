// Three 3-bit registers: a + b is 5 modulo 8, a and b differ, and c is below a.
uint a : 3;
uint b : 3;
uint c : 3;
let s = a + b;
require s == 5;
require not (a == b);
require c < a;
