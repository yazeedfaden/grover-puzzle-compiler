// A named sum that must be 7, a small r, and p at most q.
uint p : 3;
uint q : 3;
uint r : 2;
let t = p + q;
require t == 7 and r < 2;
require p <= q;
