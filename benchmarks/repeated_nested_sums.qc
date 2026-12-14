// Nested named sums used by three constraints.
uint p : 2; uint q : 2; uint r : 2; uint t : 2;
let u = p + q;
let v = u + r;
require v != 0;
require u <= 1;
require v == t;
