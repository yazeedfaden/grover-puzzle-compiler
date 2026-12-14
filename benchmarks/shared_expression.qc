// One named sum used by three constraints.
uint x : 3;
uint y : 3;
let s = x + y;
require s < 3 or s == 7;
require s != x;
