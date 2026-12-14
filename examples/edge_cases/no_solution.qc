// a == b and a < b cannot both hold: no solutions.
uint a : 3;
uint b : 3;
require a + b == 1;
require a == b;
require a < b;
