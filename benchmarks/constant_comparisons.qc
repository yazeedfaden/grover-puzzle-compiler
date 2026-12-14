// Comparisons with constants near the top of the 4-bit range.
uint x : 4;
uint y : 4;
require x < 9;
require y <= 3;
require x + 2 == y + 9;
