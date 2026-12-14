// The same sum compared twice.
uint x : 3;
uint y : 3;
let s = x + y;
require s == 5 or s == 6;
require not (s == 6 and x == y);
