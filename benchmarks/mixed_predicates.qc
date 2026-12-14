// Equality, equality with an offset, and a negated comparison.
uint x : 3;
uint y : 3;
require (x == y or x + 1 == y) and not (x < 2);
