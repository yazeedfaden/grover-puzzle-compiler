// One named sum used by three constraints.
uint x : 3; uint y : 3;
let s = x + y;
require s == 5 or s == 6;
require s < 7;
require s != 0;
